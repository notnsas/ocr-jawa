"""Create a stand-in materials/paperTexture.blend for SyntheticDoc.

The real one ships with the ETH asset pack (not reachable from here). This builds
a compatible material: named "Paper", with a GROUP node at index 2 whose node
tree contains a FRAME labelled "Document Texture" holding the texture node, plus
the four inputs the renderer randomises:

    Crumple Strength, Crumple Scale, Roughness Ink, Roughness Paper

Run with Blender:
    blender.exe --background --python scripts\\make_paper_material.py
"""

from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parent.parent
RENDER_DIR = ROOT / "third_party" / "SyntheticDoc" / "generation" / "rendering"
OUT_PATH = RENDER_DIR / "materials" / "paperTexture.blend"

GROUP_NAME = "AksaraPaperGroup"
MATERIAL_NAME = "Paper"


def build_group():
    group = bpy.data.node_groups.new(GROUP_NAME, "ShaderNodeTree")
    for socket_name, default in (
        ("Crumple Strength", 0.002),
        ("Crumple Scale", 6.0),
        ("Roughness Ink", 0.5),
        ("Roughness Paper", 0.8),
    ):
        socket = group.interface.new_socket(
            name=socket_name, in_out="INPUT", socket_type="NodeSocketFloat"
        )
        socket.default_value = default
    group.interface.new_socket(name="BSDF", in_out="OUTPUT", socket_type="NodeSocketShader")
    group.interface.new_socket(name="Color", in_out="OUTPUT", socket_type="NodeSocketColor")

    nodes, links = group.nodes, group.links
    input_node = nodes.new("NodeGroupInput")
    input_node.location = (-900, 0)
    output_node = nodes.new("NodeGroupOutput")
    output_node.location = (400, 0)

    # The renderer finds the document texture by frame label, so this frame and the
    # image node inside it are what actually gets wired.
    frame = nodes.new("NodeFrame")
    frame.label = "Document Texture"
    frame.location = (-600, -300)

    texture = nodes.new("ShaderNodeTexImage")
    texture.location = (-500, -250)
    texture.parent = frame
    texture.label = "Document"

    # Crumple: noise-driven bump, amplitudes from the group inputs.
    noise = nodes.new("ShaderNodeTexNoise")
    noise.location = (-500, 200)
    noise.inputs["Scale"].default_value = 6.0

    bump = nodes.new("ShaderNodeBump")
    bump.location = (-200, 200)
    bump.inputs["Strength"].default_value = 0.002

    # Fibre-scale noise: what actually makes paper read as paper under a key light.
    fibre = nodes.new("ShaderNodeTexNoise")
    fibre.location = (-500, -60)
    fibre.inputs["Scale"].default_value = 140.0
    fibre.inputs["Detail"].default_value = 3.0

    fibre_bump = nodes.new("ShaderNodeBump")
    fibre_bump.location = (-200, -60)
    fibre_bump.inputs["Strength"].default_value = 0.25

    # Low-frequency roughness variation, so highlights break up across the sheet.
    rough_noise = nodes.new("ShaderNodeTexNoise")
    rough_noise.location = (-500, -420)
    rough_noise.inputs["Scale"].default_value = 18.0

    rough_map = nodes.new("ShaderNodeMapRange")
    rough_map.location = (-200, -420)
    rough_map.inputs["To Min"].default_value = 0.62
    rough_map.inputs["To Max"].default_value = 0.95

    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (100, 0)
    bsdf.inputs["Roughness"].default_value = 0.8

    links.new(texture.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(texture.outputs["Color"], output_node.inputs["Color"])
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(fibre.outputs["Fac"], fibre_bump.inputs["Height"])
    links.new(bump.outputs["Normal"], fibre_bump.inputs["Normal"])
    links.new(fibre_bump.outputs["Normal"], bsdf.inputs["Normal"])
    links.new(rough_noise.outputs["Fac"], rough_map.inputs["Value"])
    links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])
    links.new(bsdf.outputs["BSDF"], output_node.inputs["BSDF"])

    # Wire the randomised inputs to the nodes they control.
    links.new(input_node.outputs["Crumple Strength"], bump.inputs["Strength"])
    links.new(input_node.outputs["Crumple Scale"], noise.inputs["Scale"])
    links.new(input_node.outputs["Roughness Paper"], bsdf.inputs["Roughness"])
    return group


def build_material(group):
    material = bpy.data.materials.new(name=MATERIAL_NAME)
    material.use_nodes = True
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()

    # Order matters: material_handler reads nodes[2].node_tree, so the group must be
    # the third node created.
    output = nodes.new("ShaderNodeOutputMaterial")
    output.location = (300, 0)
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (0, 0)
    group_node = nodes.new("ShaderNodeGroup")
    group_node.node_tree = group
    group_node.location = (-350, 0)

    links.new(group_node.outputs["BSDF"], output.inputs["Surface"])
    return material


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    for material in list(bpy.data.materials):
        bpy.data.materials.remove(material)
    for node_group in list(bpy.data.node_groups):
        bpy.data.node_groups.remove(node_group)

    group = build_group()
    material = build_material(group)
    # Without a fake user Blender drops an unassigned material when saving, and the
    # renderer then cannot find 'Paper' inside the .blend.
    group.use_fake_user = True
    material.use_fake_user = True
    bpy.context.scene.render.engine = "CYCLES"
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_PATH))
    print(f"wrote {OUT_PATH} | material '{material.name}' | group node at index "
          f"{[n.type for n in material.node_tree.nodes].index('GROUP')}")


if __name__ == "__main__":
    main()
