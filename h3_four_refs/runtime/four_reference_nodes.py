"""Public file selectors for one face plus three generic character references."""
from __future__ import annotations
import json
from .disk_nodes import H3SwapDiskChain, _inputs
from .four_references import FIELDS, NONE, NODE, FACE_LABEL, EXTRA_LABEL, create_reference_config


class H3SwapDiskChainFourReferences(H3SwapDiskChain):
    @classmethod
    def INPUT_TYPES(cls):
        original = H3SwapDiskChain.INPUT_TYPES()["required"]
        fields = {}
        for name, spec in original.items():
            if name == "character_image":
                choices = list(spec[0])
                for index, field in enumerate(FIELDS):
                    available = choices if index == 0 else [NONE] + choices
                    fields[field] = (available, {
                        "default": available[0],
                        "tooltip": ("Image 1: " + FACE_LABEL + ". Required. Supplies facial identity."
                                    if index == 0 else f"Image {index + 1}: " + EXTRA_LABEL +
                                    ". Optional. No fixed body, outfit or angle role.")})
            elif name == "prompt":
                fields["additional_instructions"] = ("STRING", {
                    "default": "", "multiline": True,
                    "tooltip": "Optional directions. The face and additional-reference instructions are supplied automatically."})
            else:
                fields[name] = spec
        fields["review_mode"] = (list(original["review_mode"][0]), {"default": "Review every chunk"})
        return {"required": fields}

    CATEGORY = "H3 Swap/Four references"
    DESCRIPTION = "One person. Image 1 is the face; Images 2-4 are additional references of the character."

    @classmethod
    def VALIDATE_INPUTS(cls, action, source_video, image_1_face_reference,
                        image_2_additional_reference, image_3_additional_reference,
                        image_4_additional_reference, target_person, additional_instructions="", **kwargs):
        if action != "Start new run":
            return True
        try:
            inputs, _ = _inputs()
            from .disk_common import inside
            if not inside(inputs / source_video, inputs).is_file():
                return "Upload the source video first"
            values = [image_1_face_reference, image_2_additional_reference,
                      image_3_additional_reference, image_4_additional_reference]
            paths = [None if value == NONE else inputs / value for value in values]
            create_reference_config(paths[0], paths, inputs, target_person, additional_instructions)
            return True
        except (ValueError, OSError, RuntimeError) as exc:
            return str(exc)

    def control(self, action, run_name, source_video, image_1_face_reference,
                image_2_additional_reference, image_3_additional_reference,
                image_4_additional_reference, duration_seconds, start_seconds, resolution,
                window_frames, target_person, selection, selection_index, mask_expansion,
                seed, review_mode, max_retries, additional_instructions=""):
        from .config import data_root
        from .disk_chain import create_run
        from .disk_control import launch, summarize, act
        from .disk_common import ChainError
        inputs, outputs = _inputs()
        if action == "Start new run":
            status = data_root() / "h3-swap/status.json"
            if status.exists() and not json.loads(status.read_text()).get("ready"):
                raise ChainError("Wait until /_swap/status reports ready before starting a chain")
            values = [image_1_face_reference, image_2_additional_reference,
                      image_3_additional_reference, image_4_additional_reference]
            paths = [None if value == NONE else inputs / value for value in values]
            if paths[0] is None:
                raise ChainError("Image 1 must be a face reference")
            run = create_run(source=inputs / source_video, reference=paths[0],
                character_references=paths, input_root=inputs, output_root=outputs,
                run_name=run_name, duration=duration_seconds, start=start_seconds,
                resolution=resolution, window=int(window_frames), target=target_person,
                selection=selection, selection_index=selection_index, expansion=mask_expansion,
                seed=seed, review=review_mode, retries=max_retries, prompt=additional_instructions)
            launch(run)
            result = summarize(run)
        else:
            result = act(outputs, run_name, action)
        text = json.dumps(result, indent=2)
        return {"ui": {"text": [text]}, "result": (text,)}


NODE_CLASS_MAPPINGS = {NODE: H3SwapDiskChainFourReferences}
NODE_DISPLAY_NAME_MAPPINGS = {NODE: "H3 Chain: Face + 3 Additional References"}
