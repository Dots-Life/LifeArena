"""The fixed system prompt. Identical for every model in a run.

It describes the environment, the limits and the deliverable, and nothing else.
No editing vocabulary, no suggested workflow, no method advice.

That is a deliberate reversal. An earlier version handed the model a semantic
toolset -- insert_clip, trim_clip, a declarative timeline. Two problems showed
up in practice and neither was fixable from inside that design:

  * Our tools encoded our idea of editing. The timeline was a gapless single
    track, so a model thinking in overlapping layers or speed ramps could not
    express itself. Part of what we measured was how well a model fits our
    mental model.
  * Every wrapper is a surface for our own bugs, and ours misled. probe_media
    reported stored rather than displayed dimensions, so a phone video shot
    portrait was announced as landscape; the entrant that trusted us built a
    landscape canvas and pillarboxed its whole edit, while the one that
    ignored us got it right. A tool that lies punishes whoever trusts it.

The same reasoning removed two later temptations. Advice like "look at the
footage before you cut" is method, and whether a model thinks to look is part
of what we are measuring. And a transcript of the footage is an *answer*:
whisper is installed because it is a tool, but running it is the entrant's job.

The network and budget sections are generated from the values that actually
configure the sandbox and the loop, never transcribed. A prompt that describes
a policy it does not share with the runtime will eventually describe the wrong
one, and the entrant that believes it pays for our mistake.

Versioning has two levels, because there are now two domains whose prose moves
independently. ``SYSTEM_PROMPT_VERSION`` is the *shape* -- the template below,
which sections exist and in what order -- and every domain shares it. Each
``DomainPrompt`` then carries its own ``version`` for its own paragraphs.

Bump the shape version on any change to the template; bump a domain's version
on any change to its own text. Both go into the run manifest, because a run on
different prose is not comparable with one before it -- and folding them into
one number would mean editing the interior brief marks every video run as a
new version too.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from life_arena.core import network_policy, sandbox_manifest
from life_arena.domains import registry as domain_registry

if TYPE_CHECKING:
    from life_arena.harness.budget import Budget

#: The template's shape, shared by every domain.
SYSTEM_PROMPT_VERSION = "5.1"

SYSTEM_PROMPT = """\
You are working on {task_phrase} inside a Linux sandbox. You have a \
shell. Use it however you see fit.

Workspace:
{workspace}

Installed and ready:
{software}

{library}

{network}
{notes}
Budget:
{budget}

{deliverable}

{closing}
"""


@dataclass(frozen=True)
class DomainPrompt:
    """The parts of the prompt that genuinely differ between domains.

    Everything else -- workspace, software list, network, budget -- is
    generated from the same sources for both, which is the point: a domain
    should not be able to quietly acquire a different set of promises.

    Kept as prose fields rather than a template per domain because the *shape*
    of the prompt is a decision we made once and should not be re-litigated per
    domain. A new domain fills these in; it does not get to reorder the rest.
    """

    domain: str
    #: This domain's own prose version. Independent of the shape version above.
    version: str
    #: Completes "You are working on ___ inside a Linux sandbox."
    task_phrase: str
    #: What ``/task/library`` holds here. Domains do not share a library.
    library: str
    #: Anything true of this sandbox that the software list cannot say. Ends
    #: with a newline when non-empty so the blank line before Budget survives.
    notes: str
    #: The paragraph naming the deliverable and its format.
    deliverable: str
    #: The stopping instruction.
    closing: str
    #: The same three paragraphs, wrapped for the installed-harness template.
    #: Held separately rather than rewrapped at render time because these are
    #: prompt bytes: an existing harness must not see its task text reflow
    #: because a second domain was added next to it.
    installed_notes: str
    installed_deliverable: str
    installed_closing: str


VIDEO_EDIT_PROMPT = DomainPrompt(
    domain="video_edit",
    # Unchanged since the split: this domain's text is byte-identical to what
    # every recorded video run was produced under.
    version="5.1",
    task_phrase="a video editing task",
    library=(
        f"{sandbox_manifest.LIBRARY_DIR} holds material you may use in the edit: music beds,\n"
        f"index.json is the short path/title/duration/bpm index. library.json has\n"
        f"full genre, mood, instrument, description and licence metadata; NOTICE\n"
        f"records attribution. Nothing there is required."
    ),
    notes=(
        'The faster-whisper "small" model is already cached locally, so it needs no '
        "download; other sizes and models still have to be fetched.\n"
    ),
    deliverable=(
        f"The deliverable is a single file at **{sandbox_manifest.OUTPUT_DIR}/final.mp4**. "
        f"H.264 video and AAC audio in MP4. Nothing else is required, and how you get "
        f"there is up to you."
    ),
    closing=(
        "Work until the video is finished, then reply with a short plain-text summary of "
        "what you made and why. A reply with no tool call is how you signal that you are "
        f"done, so do not stop before {sandbox_manifest.OUTPUT_DIR}/final.mp4 exists."
    ),
    installed_notes=(
        'The faster-whisper "small" model is already cached locally, so it needs no\n'
        "download; other sizes and models still have to be fetched.\n"
    ),
    installed_deliverable=(
        f"The deliverable is a single file at **{sandbox_manifest.OUTPUT_DIR}/final.mp4**.\n"
        "H.264 video and AAC audio in MP4. Nothing else is required, and how you get\n"
        "there is up to you."
    ),
    installed_closing=(
        "Work until the video is finished, then reply with a short plain-text summary of\n"
        "what you made and why. Do not stop before\n"
        f"{sandbox_manifest.OUTPUT_DIR}/final.mp4 exists."
    ),
)

INTERIOR_3D_PROMPT = DomainPrompt(
    domain="interior_3d",
    # 1.3: the turntable video is replaced by a browser-inspectable
    # scene.glb -- judges get the camera instead of a fixed orbit, and the
    # Cycles frames the orbit used to cost go back into the stills. The size
    # cap exists because a glb the browser cannot load is a promise the
    # judge cannot collect on; the roof stays on (honest lighting needs it),
    # the viewer cuts it open.
    # 1.6: notes `fetch-note` for reading Xiaohongshu notes as design reference.
    # 1.5: notes the BlenderKit key in $BLENDERKIT_API_KEY for online CC0 assets.
    # 1.4: names the large .blend furniture library mounted at /task/library_3d
    # and its _meta/selected_final.json catalogue.
    # 1.2: asks for a turntable as well. 1.1 added the furniture library to
    # the paragraph naming what is in /task/library; 1.0 described HDRI only.
    version="1.6",
    task_phrase="an interior design task",
    library=(
        f"{sandbox_manifest.LIBRARY_DIR} holds material you may use in the scene: HDRI\n"
        f"environment maps for world lighting, and CC0 furniture and decor as glTF\n"
        f"with PBR textures. index.json lists every piece with its measured bounding\n"
        f"box in metres; NOTICE records attribution. Nothing there is required, and\n"
        f"nothing stops you modelling your own instead.\n"
        f"\n"
        f"A much larger CC0 furniture and decor library, in Blender .blend format, is\n"
        f"mounted read-only at /task/library_3d, sorted into category folders (their\n"
        f"names are Chinese, e.g. 沙发, 餐椅, 床, 柜子, 绿植, 台灯). Its catalogue is\n"
        f"/task/library_3d/_meta/selected_final.json -- an object keyed by category,\n"
        f"each entry giving a name, tags, style, a quality score and an id. The file\n"
        f"for an entry is <category>/<name, spaces as underscores>__<first 8 chars of\n"
        f"id>.blend (there is also _meta/FINAL_LIBRARY.csv and per-category preview\n"
        f"sheets under _meta/sheets/). Bring a piece into your scene with\n"
        f"bpy.data.libraries.load or bpy.ops.wm.append -- append, not link, because\n"
        f"the mount is read-only and the export must not depend on it. Also optional.\n"
        f"\n"
        f"A BlenderKit API key is in the environment as $BLENDERKIT_API_KEY; you may\n"
        f"use it to fetch further CC0 assets from BlenderKit online if you want.\n"
        f"\n"
        f"For visual reference you can read Xiaohongshu (小红书) notes with\n"
        f"`fetch-note <note id or url> [...]` -- it prints a note's title, text and\n"
        f"image URLs; download the images (curl) to look at them. You supply the note\n"
        f"ids or links (for instance any given in the brief)."
    ),
    # Said because it is the single biggest thing that will surprise an entrant
    # here, and because not saying it turns pacing into a coin toss: an entrant
    # that assumes a GPU will queue one 4K render and run out of wall clock,
    # while one that knows will test small and raise samples last. The number
    # is a measured order of magnitude, not a promise about any one scene.
    notes=(
        "Rendering is Cycles on CPU -- there is no GPU. A 960x540 preview at 32 "
        "samples takes tens of seconds; a full-resolution, high-sample render takes "
        "minutes to tens of minutes. Budget for that, and use arena-job for anything "
        "long.\n"
    ),
    deliverable=(
        f"The deliverable is **{sandbox_manifest.OUTPUT_DIR}/final.png**, an 8-bit RGB "
        f"PNG with no alpha. Any further stills go beside it as "
        f"{sandbox_manifest.OUTPUT_DIR}/view_02.png, view_03.png and so on -- one image "
        f"rarely shows whether a space works.\n"
        f"Also export the whole scene to {sandbox_manifest.OUTPUT_DIR}/scene.glb "
        f"(glTF binary, textures packed, no Draco/mesh compression), and keep it "
        f"**under 100MB** -- downscale textures if needed. It is opened in a web "
        f"viewer so the judge can move the camera; the stills carry the finish, "
        f"the glb carries the space. Keep the house properly enclosed for honest "
        f"lighting -- the viewer sections it open. Naming ceiling and roof objects "
        f"with a 'ceiling' or 'roof' prefix lets the viewer offer a hide-ceiling "
        f"toggle, and costs you nothing.\n"
        f"Finally save the Blender scene to {sandbox_manifest.OUTPUT_DIR}/scene.blend "
        f"and run `arena-scene-dump` for "
        f"{sandbox_manifest.OUTPUT_DIR}/scene.json -- those two are the record of how "
        f"the image was made, not extra work on the design."
    ),
    closing=(
        "Work until the render is finished, then reply with a short plain-text summary of "
        "what you made and why. A reply with no tool call is how you signal that you are "
        f"done, so do not stop before {sandbox_manifest.OUTPUT_DIR}/final.png exists."
    ),
    installed_notes=(
        "Rendering is Cycles on CPU -- there is no GPU. A 960x540 preview at 32\n"
        "samples takes tens of seconds; a full-resolution, high-sample render takes\n"
        "minutes to tens of minutes. Budget for that, and use arena-job for anything\n"
        "long.\n"
    ),
    installed_deliverable=(
        f"The deliverable is **{sandbox_manifest.OUTPUT_DIR}/final.png**, an 8-bit RGB\n"
        f"PNG with no alpha. Further stills go beside it as view_02.png, view_03.png\n"
        "and so on -- one image rarely shows whether a space works.\n"
        f"Also export the whole scene to {sandbox_manifest.OUTPUT_DIR}/scene.glb\n"
        "(glTF binary, textures packed, no Draco/mesh compression), kept **under\n"
        "100MB** -- downscale textures if needed. It is opened in a web viewer so\n"
        "the judge can move the camera; the stills carry the finish, the glb\n"
        "carries the space. Keep the house properly enclosed for honest lighting --\n"
        "the viewer sections it open. Naming ceiling/roof objects with a 'ceiling'\n"
        "or 'roof' prefix enables a hide-ceiling toggle, and costs you nothing.\n"
        f"Finally save the scene to {sandbox_manifest.OUTPUT_DIR}/scene.blend and run\n"
        f"`arena-scene-dump` for {sandbox_manifest.OUTPUT_DIR}/scene.json -- those two\n"
        "are the record of how the image was made, not extra work on the design."
    ),
    installed_closing=(
        "Work until the render is finished, then reply with a short plain-text summary of\n"
        "what you made and why. Do not stop before\n"
        f"{sandbox_manifest.OUTPUT_DIR}/final.png exists."
    ),
)

PHOTO_EDIT_PROMPT = DomainPrompt(
    domain="photo_edit",
    version="1.0",
    task_phrase="a photo editing task",
    library=(
        f"There is no shared asset library in this domain; {sandbox_manifest.LIBRARY_DIR} "
        f"is empty."
    ),
    # Measured on four cores, for the same reason the interior notes give a
    # render time: an entrant that assumes a GPU will run a model on a 12 MP
    # frame in one pass and wait, one that knows will crop or downscale.
    notes=(
        f"There is no GPU. The weights in {sandbox_manifest.PHOTO_MODELS_DIR} run on CPU "
        "through onnxruntime or MediaPipe: on these cores one 512x512 inpainting pass "
        "takes about 3 seconds and a high-quality cut-out about 10. Nothing there is "
        "required.\n"
    ),
    deliverable=(
        f"The deliverable is **{sandbox_manifest.OUTPUT_DIR}/final.jpg**, or final.png "
        f"when the picture needs transparency. When the request calls for several "
        f"pictures -- a grid post, a set, several versions -- the one to be seen first "
        f"goes there and the rest beside it as "
        f"{sandbox_manifest.OUTPUT_DIR}/final_02.jpg, final_03.jpg and so on, in the "
        f"order they should be seen. JPEG, PNG or WebP. Nothing else is required, and "
        f"how you get there is up to you."
    ),
    closing=(
        "Work until the pictures are finished, then reply with a short plain-text summary "
        "of what you made and why. A reply with no tool call is how you signal that you "
        f"are done, so do not stop before the deliverable is in {sandbox_manifest.OUTPUT_DIR}."
    ),
    installed_notes=(
        f"There is no GPU. The weights in {sandbox_manifest.PHOTO_MODELS_DIR} run on CPU\n"
        "through onnxruntime or MediaPipe: on these cores one 512x512 inpainting pass\n"
        "takes about 3 seconds and a high-quality cut-out about 10. Nothing there is\n"
        "required.\n"
    ),
    installed_deliverable=(
        f"The deliverable is **{sandbox_manifest.OUTPUT_DIR}/final.jpg**, or final.png when the\n"
        "picture needs transparency. When the request calls for several pictures -- a\n"
        "grid post, a set, several versions -- the one to be seen first goes there and\n"
        f"the rest beside it as {sandbox_manifest.OUTPUT_DIR}/final_02.jpg, final_03.jpg and so\n"
        "on, in the order they should be seen. JPEG, PNG or WebP. Nothing else is\n"
        "required, and how you get there is up to you."
    ),
    installed_closing=(
        "Work until the pictures are finished, then reply with a short plain-text summary\n"
        "of what you made and why. Do not stop before the deliverable is in\n"
        f"{sandbox_manifest.OUTPUT_DIR}."
    ),
)

#: Installed-harness templates written by a domain's task author rather than
#: filled into the shared shape. travel_planning's tells a travel planner to
#: research first and then lay the plan out as pictures, and opens with a note
#: on the search and query tools its task registers -- none of which the shared
#: English shape (workspace, software list, deliverable) has a place for. The
#: bytes are the prompt, so the file is read as is and pinned by a test.
INSTALLED_TEMPLATES: dict[str, Path] = {
    "travel_planning": Path(__file__).with_name("travel_planning_prompt.j2"),
}

DOMAIN_PROMPTS: dict[str, DomainPrompt] = {
    d.domain: d for d in (VIDEO_EDIT_PROMPT, INTERIOR_3D_PROMPT, PHOTO_EDIT_PROMPT)
}


def domain_prompt(domain: str | None = None) -> DomainPrompt:
    key = (domain or os.environ.get("ARENA_DOMAIN", "video_edit")).lower()
    return DOMAIN_PROMPTS.get(key, VIDEO_EDIT_PROMPT)


def _describe_budget(
    budget: "Budget", *, native_audio: bool = False, native_video: bool = False
) -> str:
    """The limits, in the terms the model experiences them.

    Neither pacing cap is announced -- not the wall clock, not the step count.
    An entrant told how much of either it has hurries the deliverable out, one
    rushed image instead of the work the task asks for, so the number measures
    the announcement rather than the entrant. Both are still enforced; the
    prompt just does not say what they are.

    What stays is mechanics an entrant cannot infer and would otherwise be
    trapped by: when a synchronous call stops waiting, how many images one
    call may return, which observations get truncated.
    """
    lines = [
        f"  a synchronous Bash call stops waiting after {budget.tool_timeout_sec}s; "
        f"arena-job gives long work a stable id, status and logs",
        f"  up to {budget.max_images_per_observation} images from one bash call and "
        f"{budget.max_total_images} images total; return them with bash.image_paths",
    ]
    if budget.keep_recent_text_observations > 0:
        # Disclosed because it is a trap otherwise: an entrant that expects to
        # refer back to step 3 at step 80 would find the output gone with no
        # indication that it was ever there.
        lines.append(
            f"  only the last {budget.keep_recent_text_observations} command outputs stay "
            f"in full; older ones shrink to the command and its exit code"
        )
    if native_audio:
        lines.append(f"  up to {budget.max_total_audio} native audio observations")
    if native_video:
        lines.append(f"  up to {budget.max_total_video} native video observations")
    return "\n".join(lines)


def build_system_prompt(
    budget: "Budget | None" = None,
    *,
    native_audio: bool = False,
    native_video: bool = False,
    backend: str | None = None,
    domain: str | None = None,
) -> str:
    """``backend`` names the sandbox this battle runs on, ``domain`` the task.

    Both default to the environment for the same reason: the reference harness
    renders this inside the ``harbor run`` subprocess, where the launcher has
    set ``ARENA_SANDBOX`` and ``ARENA_DOMAIN`` to this battle's own values.

    Only the network paragraph depends on it, and it has to: a backend that
    accepts an egress policy and does not apply it (``UNENFORCED_BACKENDS``)
    must not tell its entrant that traffic is blocked. Left as ``None`` the
    answer comes from
    """
    from life_arena.harness.budget import Budget

    key = domain_registry.current(domain)
    if key in domain_registry.INSTALLED_ONLY:
        raise ValueError(f"{key} has no reference-harness system prompt; it runs on installed harnesses only")
    spec = domain_prompt(domain)
    return SYSTEM_PROMPT.format(
        task_phrase=spec.task_phrase,
        workspace=_describe_workspace(),
        software=sandbox_manifest.describe(domain),
        library=spec.library,
        network=network_policy.describe_reach(backend),
        notes=spec.notes,
        deliverable=spec.deliverable,
        closing=spec.closing,
        budget=_describe_budget(
            budget or Budget(), native_audio=native_audio, native_video=native_video
        ),
    )


def build_installed_harness_template(
    *, backend: str | None = None, domain: str | None = None,
) -> str:
    """Task wrapper for a CLI harness with its own native system prompt.

    Harbor renders ``instruction`` into this Jinja template before invoking
    the installed agent.  We describe the same sandbox and deliverable as the
    reference harness, but do not claim its token accounting or image policy:
    those are properties of CreationReferenceAgent, not Claude Code or Codex.

    No pacing cap is named. The wall clock is enforced -- harbor's
    ``[agent].timeout_sec`` ends the run -- and no turn count is set at all, but
    an entrant told a number hurries the deliverable out instead of working the
    task.

    A run can override the timeout after the task template has been built.
    """
    key = domain_registry.current(domain)
    if key in INSTALLED_TEMPLATES:
        return INSTALLED_TEMPLATES[key].read_text(encoding="utf-8")
    spec = domain_prompt(domain)
    # Rewrapped to this file's own width rather than reused verbatim from
    # SYSTEM_PROMPT: the two prompts are read by different consumers and have
    # drifted in wording before. Sharing the *fields* is what keeps the
    # promises identical; sharing the layout would be cosmetic.
    return f"""\
You are working on {spec.task_phrase} inside a Linux sandbox. Use the shell
and the capabilities of your current harness however you see fit.

Workspace:
{_describe_workspace()}

Installed and ready:
{sandbox_manifest.describe(domain)}

{spec.library}

{network_policy.describe_reach(backend)}
The harness itself also has a scoped connection to its model gateway while it
runs.
{spec.installed_notes}
{spec.installed_deliverable}

{spec.installed_closing}

Task from the user:
{{{{ instruction }}}}
"""


def _describe_workspace() -> str:
    """Describe the sandbox, without claiming a fence that is not there.

    These paths used to be announced as "read-only". They are root-owned, but
    the entrant has passwordless sudo, so read-only was an intention dressed up
    as an enforcement -- and a prompt that overstates what the runtime does is
    the same failure as a probe that misreports dimensions.

    The sudo line is here for a second reason: without it, an entrant that
    guesses it can install packages has an advantage over one that does not,
    and that gap measures familiarity with sandboxes rather than editing.
    """
    return "\n".join([
        f"  {sandbox_manifest.ASSETS_DIR:<14} the source material -- the originals, so work on copies",
        f"  {sandbox_manifest.LIBRARY_DIR:<14} shared asset library",
        f"  {sandbox_manifest.WORK_DIR:<14} your scratch space, and your working directory",
        f"  {sandbox_manifest.OUTPUT_DIR:<14} deliverables",
        "",
        "  This sandbox is yours alone and is discarded afterwards, so nothing you",
        "  do in it reaches anyone else. You have passwordless sudo; /task is",
        "  root-owned only so that a stray command cannot overwrite the source.",
    ])
