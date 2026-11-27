"""Minimal ComfyUI node - a template to copy.

This folder starts with an underscore, so the launcher does NOT install it.
To try it: rename the folder to `example_hello_node` (no underscore), push, re-run Cell 1.
"""


class ParadiseHelloNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"text": ("STRING", {"default": "Hello from ParadiseLAB", "multiline": False})}}

    RETURN_TYPES = ("STRING",)
    FUNCTION = "run"
    CATEGORY = "ParadiseLAB"

    def run(self, text):
        return (text,)


NODE_CLASS_MAPPINGS = {"ParadiseHelloNode": ParadiseHelloNode}
NODE_DISPLAY_NAME_MAPPINGS = {"ParadiseHelloNode": "ParadiseLAB - Hello"}
