# Polymodel MCP Server

One MCP server for external text, image, 3D, sound effect and music models across OpenAI, Google Gemini, Together AI, Pruna, fal and ElevenLabs. Built on the MCP TypeScript SDK v2 (2026-07-28 spec); it supersedes the separate `openai-mcp` and `gemini-mcp` servers.

## Models

| Alias | Modality | Underlying model | Provider |
|---|---|---|---|
| `gpt` | text | gpt-6.2-astra | OpenAI |
| `gemini` | text | gemini-4-neon | Google |
| `kimi-k3` | text | moonshotai/Kimi-K3.1-Pro | Together AI |
| `gpt-image` | image | gpt-image-2.6-sunburst | OpenAI |
| `nano-banana` | image | gemini-nano-banana-3 | Google |
| `flux-3` | image | blackforestlabs/flux-3.1/text-to-image (edit-image with reference images) | fal |
| `trellis` | 3d | fal-ai/trellis/multi | fal |
| `p-image` | image | p-image (p-image-edit with reference images) | Pruna |
| `eleven-sfx` | sound | eleven_text_to_sound_v3 | ElevenLabs |
| `eleven-music` | music | music_v2_5 | ElevenLabs |
| `eleven-music-v2` | music | music_v2 | ElevenLabs |
| `eleven-music-v1` | music | music_v1 (deprecated by ElevenLabs) | ElevenLabs |

## Setup

```sh
cp .env.example .env   # add the keys you have; models without a key are not registered
make build
```

Register with Claude Code:

```sh
claude mcp add polymodel -- node /path/to/polymodel/dist/index.js
```

## Tools

- `generate_text(model, prompt, images?, max_tokens?, temperature?, reasoning_effort?)` — `images` takes paths to PNG, JPEG or WebP files; every text model accepts them. `max_tokens` is the answer budget. Kimi K3.1 Pro and Gemini both always reason and charge that thinking against the same limit, so those providers add a reasoning allowance on top rather than letting thinking eat the answer. Each provider also maps `reasoning_effort` onto the levels it accepts.
- `generate_image(model, prompt, reference_images?, width?, height?, gif?, frame_count?, frame_duration_ms?, output_path?, return_image?)` — `reference_images` takes paths to images to edit, combine or borrow style from (up to 16 for `gpt-image`, 14 for `nano-banana`, 10 for `flux-3`, 5 for `p-image`); refer to them by order in the prompt. Defaults to 750x750; each provider snaps to its nearest supported size and reports the adjustment. `gif: true` makes an animated GIF on `gpt-image`, with 2-16 frames at 20-2000 ms each (defaults 9 and 200) and a frame size the model picks unless you set one; reference images guide the animation. The image is saved to disk and the path returned.
- `generate_3d_model(images, model?, seed?, texture_size?, mesh_simplify?, multi_image_algo?, ss_guidance_strength?, ss_sampling_steps?, slat_guidance_strength?, slat_sampling_steps?, output_path?)` — builds a textured GLB mesh from 1-8 PNG, JPEG or WebP views of one object; more angles give better geometry. The safety checker is off.
- `generate_sound_effect(prompt, model?, duration_seconds?, loop?, prompt_influence?, output_format?, output_path?, return_audio?)`
- `generate_music(prompt | composition_plan, model?, ...)` — covers every Music API option, including generation mode, finetunes, inpainting storage, lyric timestamps and C2PA signing. Saves the audio plus a `.json` file holding the composition plan the model used, so the song can be edited later.
- `create_music_plan(prompt, model?, music_length_ms?, source_composition_plan?)` — draft or revise a plan without generating audio.
- `generate_music_from_video(video_paths, model?, description?, tags?, ...)`
- `upload_music(file_path, ...)` — store your own audio for inpainting and optionally extract its plan.
- `separate_stems(file_path, stem_variation?, ...)` — two or six stems, unpacked into a directory.
- `manage_music_finetunes(action, ...)` — list, get, create, update or delete finetunes.
- `list_models()` — registered models with capabilities, including how many input images each accepts.
- `get_version()`

Tools for a modality appear only when a key for one of its providers is set.

## Adding a model

Implement `TextModel`, `ImageModel`, `MeshModel`, `SoundModel` or `MusicModel` from `src/domain/types.ts` and register it in `src/index.ts`. The tool layer only depends on the `ModelRegistry`, so no other changes are needed.
