# Sources and reproducibility

Verified against upstream documentation and source on December 19, 2026. Existing repository baseline: `962a29a13265c7678272471c306ed4c2e3727a70`.

## Official upstream projects

- ImageSR: https://github.com/kandinskylab/kandinsky-image-sr
- ImageSR ComfyUI instructions: https://github.com/kandinskylab/kandinsky-image-sr/blob/main/comfyui/README.md
- Image model: https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0
- VideoSR: https://github.com/kandinskylab/kandinsky-video-sr
- VideoSR ComfyUI instructions: https://github.com/kandinskylab/kandinsky-video-sr/blob/main/comfyui/README.md
- Video model: https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers
- ComfyUI: https://github.com/Comfy-Org/ComfyUI
- PyTorch CUDA installation combinations: https://pytorch.org/get-started/previous-versions/

## Pins and download behavior

`manifest.json` records exact upstream source commits. ImageSR is pinned to the official baked-modulation BF16 model revision `44f95143faaac940723baba66e82ad01e8f0cba7`. The VSR model's branch is resolved to a commit once at Docker build; `resolved-models.json` records it, and all pod downloads use that revision. Both local bundles are validated for required files. Model download metadata and cache are kept on the persistent volume. No model weights are bundled in this source update.

Python constraints preserve PyTorch 2.11.0 / torchvision 0.26.0 / torchaudio 2.11.0 with CUDA 12.8. Diffusers is pinned to 0.42.0. The remaining dependencies use the upstream compatibility bounds; the image records `pip-freeze.txt`. This is not a fully hash-locked Python environment. A container digest from a successful build is the reproducible deployment unit. The NVIDIA base tag can be updated by its publisher; the published final digest captures the actual build result.

## Scope and licenses

The models and node implementations are upstream work, not authored here. This package supplies integration, editable graphs, non-generative media utilities, tests and deployment configuration. It does not redistribute upstream model weights or claim that the custom graphs are unmodified official examples.

The image project and node package carry MIT licensing. The video repository and its standalone Comfy extension do not have one uniform license: the extension includes an Apache-2.0 LICENSE, with additional upstream component notices. ComfyUI and other dependencies retain their respective licenses. Source clones are kept at build time with their LICENSE/NOTICE files; .git metadata is removed. Review the pinned upstream model cards and license files for your intended use. Do not interpret this integration as a blanket MIT license for all components.

## Fidelity and comparisons

Full BF16 original 4B ImageSR is the fidelity-first baseline. Accelerated 4B is optional, not a more accurate model. Flash 2B, quantized weights and TAEF1 are intentionally not downloaded. Video uses the official distilled two-step bundle and complete matching configurations. ImageSR's official Comfy node has no exposed seed widget. Video seed defaults to fixed 42.

The video model's temporal resampling, frame cap and trained schedule come from its official node implementation. Source-size delivery is conventional downsampling after 2x VSR, not an undocumented native 1x model. The output is restoration/reconstruction, not forensic recovery or proof of identity.
