import { nearestAspectRatio, sniffImage, toDataUrl } from '../domain/imageInfo.js';
import { ImageModel, ImageRequest, ImageResult, MeshModel, MeshRequest, MeshResult, ModelInfo } from '../domain/types.js';

const QUEUE_URL = 'https://queue.fal.run';
const IMAGE_MODEL = 'blackforestlabs/flux-3.1/text-to-image';
const EDIT_MODEL = 'blackforestlabs/flux-3.1/edit-image';
const TRELLIS_MODEL = 'fal-ai/trellis/multi';
const MAX_TRELLIS_IMAGES = 8;
const MAX_REFERENCE_IMAGES = 10;
const MAX_SAFETY_TOLERANCE = 4;
const POLL_INTERVAL_MS = 1000;
// 4k renders and 2048 textures can take several minutes.
const POLL_TIMEOUT_MS = 10 * 60_000;

const ASPECT_RATIOS = ['21:9', '2:1', '16:9', '3:2', '7:5', '4:3', '5:4', '1:1', '4:5', '3:4', '5:7', '2:3', '9:16', '1:2'];

// Each tier holds about edge² pixels spread over the chosen aspect ratio,
// so 2k at 16:9 renders 2731x1536.
const RESOLUTION_TIERS: Array<[string, number]> = [
  ['1k', 1024],
  ['2k', 2048],
  ['4k', 4096],
];

/** FLUX 3.1 takes a resolution tier rather than pixels; pick the smallest tier covering the requested area. */
function resolutionTier(width: number, height: number): string {
  const area = width * height;
  return RESOLUTION_TIERS.find(([, edge]) => area <= edge * edge)?.[0] ?? '4k';
}

interface QueueStatus {
  status?: string;
  response_url?: string;
  status_url?: string;
}

/** Submit to fal's queue, poll until done, and return the result JSON. */
async function runQueue<T>(apiKey: string, model: string, input: Record<string, unknown>): Promise<T> {
  const headers = { Authorization: `Key ${apiKey}`, 'Content-Type': 'application/json' };
  const submit = await fetch(`${QUEUE_URL}/${model}`, { method: 'POST', headers, body: JSON.stringify(input) });
  if (!submit.ok) throw new Error(`fal API error ${submit.status}: ${await submit.text()}`);

  let job = (await submit.json()) as QueueStatus;
  const { status_url: statusUrl, response_url: responseUrl } = job;
  if (!statusUrl || !responseUrl) throw new Error(`fal returned no queue URLs: ${JSON.stringify(job)}`);

  const deadline = Date.now() + POLL_TIMEOUT_MS;
  while (job.status !== 'COMPLETED') {
    if (Date.now() > deadline) throw new Error('fal request timed out');
    await new Promise((resolve) => setTimeout(resolve, POLL_INTERVAL_MS));
    const poll = await fetch(statusUrl, { headers });
    if (!poll.ok) throw new Error(`fal status error ${poll.status}: ${await poll.text()}`);
    job = (await poll.json()) as QueueStatus;
  }

  // A failed job still reports COMPLETED; the error surfaces on the result fetch.
  const result = await fetch(responseUrl, { headers });
  if (!result.ok) throw new Error(`fal request failed ${result.status}: ${await result.text()}`);
  return (await result.json()) as T;
}

async function download(url: string): Promise<Buffer> {
  if (url.startsWith('data:')) return Buffer.from(url.slice(url.indexOf(',') + 1), 'base64');
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Failed to download ${url}: ${response.status}`);
  return Buffer.from(await response.arrayBuffer());
}

export class FluxImageModel implements ImageModel {
  readonly info: ModelInfo = {
    alias: 'flux-3',
    provider: 'fal',
    modality: 'image',
    underlyingModel: IMAGE_MODEL,
    description: `FLUX 3.1 Image served by fal, switching to FLUX 3.1 Edit when given reference images (up to ${MAX_REFERENCE_IMAGES}); sizes snap to the nearest preset aspect ratio and resolution tier (1k, 2k, 4k)`,
    maxInputImages: MAX_REFERENCE_IMAGES,
  };

  constructor(private apiKey: string) {}

  async generateImage(req: ImageRequest): Promise<ImageResult> {
    const aspectRatio = nearestAspectRatio(req.width, req.height, ASPECT_RATIOS);
    const resolution = resolutionTier(req.width, req.height);
    const model = req.referenceImages?.length ? EDIT_MODEL : IMAGE_MODEL;
    const result = await runQueue<{ images?: Array<{ url?: string }> }>(this.apiKey, model, {
      prompt: req.prompt,
      aspect_ratio: aspectRatio,
      resolution,
      output_format: 'png',
      safety_tolerance: MAX_SAFETY_TOLERANCE,
      ...(req.referenceImages?.length ? { image_urls: req.referenceImages.map(toDataUrl) } : {}),
    });
    const url = result.images?.[0]?.url;
    if (!url) throw new Error('fal returned no image');
    const bytes = await download(url);

    const sniffed = sniffImage(bytes);
    const width = sniffed?.width ?? req.width;
    const height = sniffed?.height ?? req.height;
    return {
      base64: bytes.toString('base64'),
      mimeType: sniffed?.mimeType ?? 'image/png',
      width,
      height,
      model,
      sizeNote:
        width !== req.width || height !== req.height
          ? `requested ${req.width}x${req.height}, rendered at ${aspectRatio} ${resolution} as ${width}x${height} (FLUX 3.1 supports only preset sizes)`
          : undefined,
    };
  }
}

export class TrellisMeshModel implements MeshModel {
  readonly info: ModelInfo = {
    alias: 'trellis',
    provider: 'fal',
    modality: '3d',
    underlyingModel: TRELLIS_MODEL,
    description: `TRELLIS served by fal: builds a textured GLB mesh from 1-${MAX_TRELLIS_IMAGES} images of one object, ideally from different angles`,
    maxInputImages: MAX_TRELLIS_IMAGES,
  };

  constructor(private apiKey: string) {}

  async generateMesh(req: MeshRequest): Promise<MeshResult> {
    const result = await runQueue<{ model_mesh?: { url?: string; file_name?: string } }>(this.apiKey, TRELLIS_MODEL, {
      image_urls: req.images.map(toDataUrl),
      enable_safety_checker: false,
      seed: req.seed,
      texture_size: req.textureSize,
      mesh_simplify: req.meshSimplify,
      multiimage_algo: req.multiImageAlgo,
      ss_guidance_strength: req.ssGuidanceStrength,
      ss_sampling_steps: req.ssSamplingSteps,
      slat_guidance_strength: req.slatGuidanceStrength,
      slat_sampling_steps: req.slatSamplingSteps,
    });
    const mesh = result.model_mesh;
    if (!mesh?.url) throw new Error('fal returned no mesh');
    const extension = mesh.file_name?.match(/\.([A-Za-z0-9]+)$/)?.[1]?.toLowerCase() ?? 'glb';
    return { bytes: await download(mesh.url), extension, model: TRELLIS_MODEL };
  }
}

export function createFalModels(apiKey: string): [ImageModel, MeshModel] {
  return [new FluxImageModel(apiKey), new TrellisMeshModel(apiKey)];
}
