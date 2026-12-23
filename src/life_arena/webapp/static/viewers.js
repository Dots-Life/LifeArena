import { shoppingViewer } from "./shopping_viewer.js";
// Artifact viewers, keyed by the `artifact.viewer` field the server sends.
// The image viewer includes a turntable video in the strip of stills.

const el = (tag, cls, text) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
};

function placeholder(host, message, tone = "muted") {
  host.replaceChildren(el("div", `viewer-placeholder ${tone}`, message));
}

// "Seen" is per medium, not per element. The vote stays shut until the judge
// has actually looked at both sides -- with video that means played, because a
// poster frame is not a look at the edit. A still has no such gap: it is either
// on screen or it is not. Hard-coding the video rule kept the interior-design
// domain permanently unvotable, since an <img> fires neither play nor
// timeupdate, so each viewer now answers the question in its own terms.
function onceLoaded(img, callback) {
  if (img.complete && img.naturalWidth > 0) {
    callback();
    return;
  }
  img.addEventListener("load", callback, { once: true });
}

export function openImageLightbox(sources, index, alt, onChange) {
  const dialog = el("dialog", "lightbox");
  dialog.setAttribute("aria-label", "图片预览");
  const body = el("div", "lightbox-body");
  const big = el("img", "lightbox-media");
  big.src = sources[index];
  big.alt = alt || "";
  big.draggable = false;
  body.append(big);
  const close = el("button", "lightbox-close", "×");
  close.type = "button";
  close.setAttribute("aria-label", "关闭大图");
  close.title = "关闭（Esc）";
  close.addEventListener("click", () => dialog.close());
  const hint = el("div", "lightbox-hint", "滚轮缩放 · 拖动查看 · Esc 关闭");
  dialog.append(body, close, hint);
  dialog.addEventListener("click", (e) => {
    if (e.target === dialog || e.target === body) dialog.close();
  });
  dialog.addEventListener("close", () => dialog.remove());

  let scale = 1, x = 0, y = 0, drag = null;
  const render = () => {
    const limitX = Math.max(0, (big.clientWidth * scale - body.clientWidth) / 2);
    const limitY = Math.max(0, (big.clientHeight * scale - body.clientHeight) / 2);
    x = Math.max(-limitX, Math.min(limitX, x));
    y = Math.max(-limitY, Math.min(limitY, y));
    big.style.transform = `translate(${x}px, ${y}px) scale(${scale})`;
    big.style.cursor = drag ? "grabbing" : (scale > 1 ? "grab" : "default");
  };
  if (sources.length > 1) {
    const prev = el("button", "lightbox-nav lightbox-prev", "‹");
    const next = el("button", "lightbox-nav lightbox-next", "›");
    const counter = el("div", "lightbox-counter");
    counter.setAttribute("role", "status");
    const update = () => {
      const focused = document.activeElement;
      prev.disabled = index === 0;
      next.disabled = index === sources.length - 1;
      counter.textContent = `${index + 1} / ${sources.length}`;
      if (focused === prev && prev.disabled) next.focus();
      if (focused === next && next.disabled) prev.focus();
    };
    const change = (step) => {
      const target = index + step;
      if (target < 0 || target >= sources.length) return;
      if (drag) big.releasePointerCapture(drag.id);
      drag = null;
      scale = 1; x = 0; y = 0;
      index = target;
      big.src = sources[index];
      render();
      update();
      onChange?.(index);
    };
    for (const [button, label, step] of [[prev, "上一张（←）", -1], [next, "下一张（→）", 1]]) {
      button.type = "button";
      button.title = label;
      button.setAttribute("aria-label", label);
      button.addEventListener("click", () => change(step));
    }
    dialog.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
      e.preventDefault();
      change(e.key === "ArrowRight" ? 1 : -1);
    });
    update();
    dialog.append(prev, next, counter);
  }
  body.addEventListener("wheel", (e) => {
    e.preventDefault();
    if (!big.naturalWidth || !big.clientWidth) return;
    const rect = body.getBoundingClientRect();
    const delta = e.deltaY * (e.deltaMode === 1 ? 16 : (e.deltaMode === 2 ? rect.height : 1));
    // A long page must be zoomable to its original pixels, not just a fixed multiple of the thumbnail.
    const maxScale = Math.max(8, 2 * big.naturalWidth / big.clientWidth);
    const next = Math.max(1, Math.min(maxScale, scale * Math.exp(-delta / 500)));
    const px = e.clientX - rect.left - rect.width / 2;
    const py = e.clientY - rect.top - rect.height / 2;
    x = px - (px - x) * next / scale;
    y = py - (py - y) * next / scale;
    scale = next;
    render();
  }, { passive: false });
  big.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || e.isPrimary === false || scale === 1) return;
    e.preventDefault();
    drag = { id: e.pointerId, x: e.clientX, y: e.clientY };
    big.setPointerCapture(e.pointerId);
    render();
  });
  big.addEventListener("pointermove", (e) => {
    if (!drag || drag.id !== e.pointerId) return;
    x += e.clientX - drag.x;
    y += e.clientY - drag.y;
    drag.x = e.clientX;
    drag.y = e.clientY;
    render();
  });
  const stopDrag = (e) => {
    if (!drag || drag.id !== e.pointerId) return;
    drag = null;
    render();
  };
  for (const event of ["pointerup", "pointercancel", "lostpointercapture"]) {
    big.addEventListener(event, stopDrag);
  }
  document.body.append(dialog);
  dialog.showModal();
  render();
}

const videoViewer = {
  mount(host, { src, side }) {
    const video = el("video", "artifact-video");
    video.src = src;
    video.controls = true;
    // 打开就开始缓冲，不等评委点播放：评委读题、看另一侧的时候它已经在下了。
    // 浏览器只缓冲前面一段，几百 MB 的长片不会整片拉下来。
    video.preload = "auto";
    video.playsInline = true;
    video.dataset.side = side;
    host.replaceChildren(video);
    return {
      element: video,
      // Playback controls the battle view can drive for both sides at once.
      play: () => video.play().catch(() => {}),
      pause: () => video.pause(),
      seek: (t) => { try { video.currentTime = t; } catch { /* not seekable yet */ } },
      currentTime: () => video.currentTime,
      duration: () => video.duration,
      onTime: (fn) => video.addEventListener("timeupdate", fn),
      whenSeen: (fn) => {
        video.addEventListener("play", fn, { once: true });
        video.addEventListener("timeupdate", () => {
          if (video.currentTime > 1) fn();
        });
      },
    };
  },
};

const imageViewer = {
  mount(host, { src, extraSrcs = [], motionSrc = null, side }) {
    const sources = [src, ...extraSrcs];
    const shots = [
      ...sources.map((s) => ({ kind: "image", src: s })),
      ...(motionSrc ? [{ kind: "motion", src: motionSrc }] : []),
    ];
    let current = 0;

    const img = el("img", "artifact-image");
    img.alt = `Entry ${side.toUpperCase()} render`;
    // Not lazy: this one is the artifact, it is in view, and a still that has
    // not decoded yet is a still the judge has not seen.
    img.loading = "eager";
    img.src = shots[0].src;
    img.tabIndex = 0;
    img.title = "点击查看大图";
    img.setAttribute("role", "button");
    img.setAttribute("aria-label", "查看大图");
    img.addEventListener("click", () => openImageLightbox(sources, current, img.alt, show));
    img.addEventListener("keydown", (e) => {
      if (e.key !== "Enter" && e.key !== " ") return;
      e.preventDefault();
      img.click();
    });

    if (shots.length === 1) {
      host.replaceChildren(img);
      return { element: img, whenSeen: (fn) => onceLoaded(img, fn) };
    }

    // One <video> kept alongside the <img> rather than swapped in and out:
    // rebuilding it on every click would refetch the clip and restart the
    // orbit, and a judge flicking between a still and the motion is comparing
    // them, not starting over.
    let video = null;
    if (motionSrc) {
      video = el("video", "artifact-video artifact-turntable");
      Object.assign(video, {
        src: motionSrc, loop: true, muted: true, playsInline: true,
        preload: "metadata",
      });
      video.hidden = true;
    }

    // A strip rather than arrows: the judge is comparing two entries, and
    // having to click through to discover how many views there are makes the
    // two sides feel different sizes. Seeing the count at a glance is part of
    // reading the entry.
    const strip = el("div", "shot-strip");
    const dots = shots.map((shot, i) => {
      const b = el("button", "shot");
      b.type = "button";
      b.title = shot.kind === "motion"
        ? "转台" : (i === 0 ? "主图" : `机位 ${i + 1}`);
      // The motion thumbnail borrows the hero frame: a <video> poster is not
      // guaranteed before metadata loads, and an empty box in the strip reads
      // as a broken shot.
      const thumb = el("img");
      thumb.src = shot.kind === "motion" ? shots[0].src : shot.src;
      thumb.loading = "lazy";
      thumb.alt = "";
      b.append(thumb);
      if (shot.kind === "motion") b.append(el("span", "shot-badge", "▶"));
      b.addEventListener("click", () => show(i));
      strip.append(b);
      return b;
    });

    function show(i) {
      current = i;
      const shot = shots[i];
      if (shot.kind === "motion" && video) {
        img.hidden = true;
        video.hidden = false;
        video.play().catch(() => {});
      } else {
        if (video) { video.pause(); video.hidden = true; }
        img.hidden = false;
        img.src = shot.src;
      }
      dots.forEach((b, n) => b.setAttribute("aria-current", String(n === i)));
    }
    show(0);

    // Arrow keys work once a thumbnail has focus, so a judge can flick
    // between views without hunting for the next target.
    strip.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      e.preventDefault();
      const next = (current + (e.key === "ArrowRight" ? 1 : -1) + shots.length)
        % shots.length;
      show(next);
      dots[next].focus();
    });

    // Auto-advance: a judge comparing two entries side by side should not
    // need four hands. One click cycles the strip every few seconds; any
    // manual interaction stops it -- the judge taking over always wins.
    let timer = null;
    const play = el("button", "shot shot-play");
    play.type = "button";
    play.title = "自动翻页";
    play.textContent = "▶";
    const stopAuto = () => {
      if (timer) { clearInterval(timer); timer = null; play.textContent = "▶"; }
    };
    img.addEventListener("click", stopAuto);
    play.addEventListener("click", () => {
      if (timer) { stopAuto(); return; }
      play.textContent = "⏸";
      timer = setInterval(() => show((current + 1) % shots.length), 2500);
    });
    strip.append(play);
    strip.addEventListener("click", (e) => {
      if (e.target !== play && !play.contains(e.target)) stopAuto();
    });

    const wrap = el("div", "shot-wrap");
    wrap.append(img, ...(video ? [video] : []), strip);
    host.replaceChildren(wrap);
    return { element: img, whenSeen: (fn) => onceLoaded(img, fn) };
  },
};

// The inspectable 3D export. Two design points carry it past the roofed-house
// problem -- an honestly lit interior is *enclosed*, and an enclosed glb from
// outside is a shoebox:
//   * a horizontal clipping plane with a height slider sections the house
//     open at render level, needing nothing from the entrant;
//   * "进入室内" jumps the camera to positions inside the model's bounds, so
//     the judge can also walk the space the way the entrant's own renders did.
// Objects named ceiling*/roof* additionally get a visibility toggle -- a
// convention the prompt suggests, never requires.

// 键盘移动：WASD 沿视线的水平方向前后左右，Q/E 下降上升。返回这一帧相机要挪
// 的位移（相机和环绕中心一起挪，朝向不变）。俯视时视线没有水平分量，改用画面
// 的上方当「前」，否则俯视全屋时按 W 不动。
const MOVE_KEYS = new Set(["KeyW", "KeyA", "KeyS", "KeyD", "KeyQ", "KeyE"]);
export function keyMoveDelta(THREE, camera, held, distance) {
  const up = new THREE.Vector3(0, 1, 0);
  const fwd = camera.getWorldDirection(new THREE.Vector3()).setY(0);
  if (fwd.lengthSq() < 1e-6) {
    fwd.copy(camera.up).applyQuaternion(camera.quaternion).setY(0);
  }
  fwd.normalize();
  const right = new THREE.Vector3().crossVectors(fwd, up).normalize();
  const d = new THREE.Vector3();
  if (held.has("KeyW")) d.add(fwd);
  if (held.has("KeyS")) d.sub(fwd);
  if (held.has("KeyD")) d.add(right);
  if (held.has("KeyA")) d.sub(right);
  if (held.has("KeyE")) d.y += 1;
  if (held.has("KeyQ")) d.y -= 1;
  return d.lengthSq() ? d.normalize().multiplyScalar(distance) : d;
}

const model3dViewer = {
  mount(host, { src, side, defaultCut = 62 }) {
    const wrap = el("div", "m3d-wrap");
    const bar = el("div", "m3d-bar");
    const status = el("div", "viewer-placeholder muted", "正在加载 3D 模型…");
    wrap.append(status, bar);
    host.replaceChildren(wrap);

    let seenFn = null;
    let seen = false;
    // 评委在这一侧 3D 里花了多少工夫，评题页投票时一起交，只记录、不进投票
    // 闸门：模型在屏幕上、网页在前台的累计毫秒数，和拖动次数（按住拖一次算
    // 一次；滚轮连着滚算一次，停 0.5 秒以上再滚才算下一次，不然滚一下记十几次），
    // 以及键盘移动次数（按住移动键算一次，松开所有移动键后再按才算下一次）。
    const usage = { ms: 0, drags: 0, moves: 0 };
    const markSeen = () => {
      if (!seen) { seen = true; seenFn?.(); }
    };
    // 装不出来要让页面知道：只有 3D 可看的一侧靠它开投票闸门，不说就把评委
    // 锁死了。用 error 事件，和图片、视频装不出来时浏览器自己发的是同一个约定。
    const fail = (text) => {
      status.textContent = text;
      wrap.dispatchEvent(new Event("error"));
    };

    (async () => {
      let THREE, GLTFLoader, DRACOLoader, OrbitControls, renderer;
      try {
        THREE = await import("three");
        ({ GLTFLoader } = await import("./vendor/loaders/GLTFLoader.js"));
        // 装修域的 glb 是 Draco 压缩的（中位 54MB → 7MB，评委等待 8 秒 → 1 秒）。
        // 没有这个解码器，GLTFLoader 会直接抛
        // "No DRACOLoader instance provided"，模型一片空白。未压缩的文件
        // 照走原路，挂上它不影响。
        ({ DRACOLoader } = await import("./vendor/loaders/DRACOLoader.js"));
        ({ OrbitControls } = await import("./vendor/controls/OrbitControls.js"));
        // 浏览器开不了 WebGL 时在这里抛错，和组件下不来一样是装不出来。
        renderer = new THREE.WebGLRenderer({ antialias: true });
      } catch (e) {
        fail(`3D 组件加载失败：${e.message}`);
        return;
      }
      renderer.localClippingEnabled = true;
      renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 2));
      // AgX tone mapping to match the renders: Blender 4.x uses AgX as its
      // default view transform, so final.png is already AgX-mapped. Using the
      // same curve here lines up the 3D view's colour/exposure with the render
      // (Neutral kept raw material colour, which read brighter/more saturated
      // than the render). Still not identical -- offline path tracing with the
      // entry's own lights vs real-time raster under uniform light -- but the
      // colour grade now agrees.
      renderer.toneMapping = THREE.AgXToneMapping;
      renderer.toneMappingExposure = 1.0;
      renderer.outputColorSpace = THREE.SRGBColorSpace;
      const scene = new THREE.Scene();
      scene.background = new THREE.Color(0x1c1c1a);
      const camera = new THREE.PerspectiveCamera(58, 16 / 9, 0.05, 500);
      const controls = new OrbitControls(camera, renderer.domElement);
      controls.enableDamping = true;
      // 平移改由 WASD 做：Shift+拖动、右键拖动不再平移，拖动只转视角。
      controls.enablePan = false;

      // A faint neutral environment, only so glass / metal / clearcoat surfaces
      // have something to reflect (they render black otherwise) and to stand in
      // for the global-illumination fill that real-time raster lacks. Kept low
      // so it does not wash out the entry's own lighting.
      const pmrem = new THREE.PMREMGenerator(renderer);
      const envScene = new THREE.Scene();
      const envBox = new THREE.Mesh(
        new THREE.BoxGeometry(30, 30, 30),
        new THREE.MeshStandardMaterial({
          side: THREE.BackSide, metalness: 0, roughness: 1,
          emissive: 0x9a9a98, emissiveIntensity: 1,
        }),
      );
      envScene.add(envBox);
      scene.environment = pmrem.fromScene(envScene, 0.04).texture;
      scene.environmentIntensity = 0.3;
      pmrem.dispose();
      // No viewer lights of our own: the .glb carries the entry's own lights,
      // and the point is to show the space lit the way it was designed and
      // rendered. They are kept (and normalised) when the model loads below.

      // Cut fraction of the box height above which everything is clipped.
      // 100 = no cut. The default is a dollhouse cut: an enclosed house
      // opened at load, instead of a roof shell the viewer must fight past.
      const DEFAULT_CUT = defaultCut;
      const clipPlane = new THREE.Plane(new THREE.Vector3(0, -1, 0), 1e9);
      const applyCut = (value, box, size) => {
        const frac = Number(value) / 100;
        clipPlane.constant = frac >= 1
          ? 1e9
          : box.min.y + (size.y || 1) * Math.max(frac, 0.02);
      };

      let gltf;
      try {
        const loader = new GLTFLoader();
        // Decode compressed models locally so the panel can work offline.
        const draco = new DRACOLoader().setDecoderPath("./vendor/draco/");
        loader.setDRACOLoader(draco);
        // 大的 glb 有几百 MB，要下几分钟：报出下到哪了，评委才分得清是在下还是坏了。
        const mb = (bytes) => Math.round(bytes / 1048576);
        gltf = await loader.loadAsync(src, (e) => {
          status.textContent = e.lengthComputable
            ? `正在加载 3D 模型… ${mb(e.loaded)} / ${mb(e.total)} MB`
            : `正在加载 3D 模型… 已下载 ${mb(e.loaded)} MB`;
        });
      } catch (e) {
        renderer.dispose();
        renderer.forceContextLoss();
        fail(`模型加载失败：${e.message || "文件无法解析"}`);
        return;
      }
      status.remove();
      wrap.insertBefore(renderer.domElement, bar);
      scene.add(gltf.scene);

      const ceilings = [];
      const glbLights = [];
      gltf.scene.traverse((node) => {
        if (node.isLight) { glbLights.push(node); return; }
        if (node.isMesh) {
          node.castShadow = true;
          node.receiveShadow = true;
          node.material = Array.isArray(node.material)
            ? node.material.map((m) => (m.clippingPlanes = [clipPlane], m))
            : ((node.material.clippingPlanes = [clipPlane]), node.material);
          if (/^(ceiling|roof)/i.test(node.name)) ceilings.push(node);
        }
      });
      // Keep the entry's own lights -- they carry the warm colour and direction
      // that make the render look the way it does; stripping them left the scene
      // cold and hue-shifted (brown reading as blue). But Blender exports them in
      // physical units (intensities in the thousands), which blow the real-time
      // view out. Scale them all by one factor so the brightest lands in a sane
      // range: absolute exposure is fixed while the relative balance the model
      // designed is preserved exactly.
      let sun = null;
      if (glbLights.length) {
        const maxI = Math.max(...glbLights.map((l) => l.intensity || 0), 1);
        const k = 6 / maxI;
        glbLights.forEach((l) => { l.intensity = (l.intensity || 0) * k; });
      } else {
        // 兜底：这份 glb 没带灯（模型没布灯，或导出时被剥掉）。只剩 0.3 的
        // 环境反射时整个场景近乎黑，评委没法看。给一套中性灯架，并开阴影
        // 换取形体感——有作品灯时不开，忠实还原作品自己的布光。
        scene.add(new THREE.HemisphereLight(0xdfe8ff, 0x38332a, 0.5));
        sun = new THREE.DirectionalLight(0xffffff, 0.85);
        sun.castShadow = true;
        sun.shadow.mapSize.set(2048, 2048);
        sun.shadow.bias = -0.0004;
        scene.add(sun);
        const fill = new THREE.DirectionalLight(0xffe9c4, 0.2);
        fill.position.set(-5, 4, -6);
        scene.add(fill);
        renderer.shadowMap.enabled = true;
        renderer.shadowMap.type = THREE.PCFSoftShadowMap;
      }

      const box = new THREE.Box3().setFromObject(gltf.scene);
      const size = box.getSize(new THREE.Vector3());
      const centre = box.getCenter(new THREE.Vector3());
      const radius = Math.max(size.x, size.z) || 1;
      if (sun) {
        // Shadow frustum sized to the model, or everything outside the
        // default 10-unit box renders unshadowed and flat.
        const shadowCam = sun.shadow.camera;
        shadowCam.left = -radius; shadowCam.right = radius;
        shadowCam.top = radius; shadowCam.bottom = -radius;
        shadowCam.far = radius * 6;
        sun.position.set(centre.x + radius, box.max.y + radius,
                         centre.z + radius * 0.6);
        sun.target.position.copy(centre);
        scene.add(sun.target);
      }
      controls.target.copy(centre);
      // First paint = a dollhouse view: high but slightly oblique, onto the
      // default cut. Straight down flattens walls into invisible lines; a
      // 45-degree start showed the outside of a wall and nothing else.
      camera.position.set(centre.x + radius * 0.45, box.max.y + radius * 0.95,
                          centre.z + radius * 0.45);

      // -- controls bar ---------------------------------------------------
      const addBtn = (label, fn) => {
        const b = el("button", "ghost m3d-btn", label);
        b.type = "button";
        b.addEventListener("click", fn);
        bar.append(b);
        return b;
      };
      addBtn("俯视全屋", () => {
        camera.position.set(centre.x + radius * 0.45, box.max.y + radius * 0.95,
                            centre.z + radius * 0.45);
        controls.target.copy(centre);
      });
      addBtn("进入室内", () => {
        // A blind spawn point lands inside a wall more often than not
        // (measured: the first battle's preset filled the frame with one).
        // Probe a grid of candidates with horizontal rays at eye height and
        // stand where the nearest obstacle is farthest away.
        const eye = box.min.y + 1.45;
        const ray = new THREE.Raycaster();
        ray.far = radius;
        const dirs = [];
        for (let a = 0; a < 8; a++) {
          dirs.push(new THREE.Vector3(Math.cos(a * Math.PI / 4), 0,
                                      Math.sin(a * Math.PI / 4)));
        }
        let best = null;
        for (const fx of [-0.28, -0.14, 0, 0.14, 0.28]) {
          for (const fz of [-0.28, -0.14, 0, 0.14, 0.28]) {
            const pos = new THREE.Vector3(centre.x + size.x * fx, eye,
                                          centre.z + size.z * fz);
            let clearance = Infinity;
            let farthest = -1;
            let openDir = dirs[0];
            for (const d of dirs) {
              ray.set(pos, d);
              const hit = ray.intersectObject(gltf.scene, true)[0];
              const dist = hit ? hit.distance : ray.far;
              if (dist < clearance) clearance = dist;
              if (dist > farthest) { farthest = dist; openDir = d; }
            }
            if (!best || clearance > best.clearance) {
              best = { pos, clearance, openDir };
            }
          }
        }
        camera.position.copy(best.pos);
        controls.target.copy(best.pos).addScaledVector(best.openDir, 3)
          .setY(eye - 0.2);
      });
      if (ceilings.length) {
        let hidden = false;
        addBtn("隐藏天花", function () {
          hidden = !hidden;
          ceilings.forEach((n) => { n.visible = !hidden; });
          this.textContent = hidden ? "显示天花" : "隐藏天花";
        });
      }
      let spinning = false;
      addBtn("自动环绕", function () {
        spinning = !spinning;
        controls.autoRotate = spinning;
        controls.autoRotateSpeed = 1.2;
        this.textContent = spinning ? "停止环绕" : "自动环绕";
      });

      const cut = el("input", "m3d-cut");
      cut.type = "range";
      cut.min = "0"; cut.max = "100"; cut.value = String(DEFAULT_CUT);
      cut.title = "剖切高度：切掉此高度以上的部分，看进封顶的房子（拉满 = 不切）";
      applyCut(DEFAULT_CUT, box, size);
      cut.addEventListener("input", () => applyCut(cut.value, box, size));
      const cutLabel = el("span", "m3d-cutlabel", "剖切");
      bar.append(cutLabel, cut);

      const resize = () => {
        const w = wrap.clientWidth || 640;
        const h = Math.max(wrap.clientHeight - bar.offsetHeight, 240);
        renderer.setSize(w, h);
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
      };
      const observer = new ResizeObserver(resize);
      observer.observe(wrap);
      resize();

      let interacted = false;
      controls.addEventListener("start", () => { interacted = true; markSeen(); });

      // 选中哪一侧，键盘就只动哪一侧：点画面选中（加高亮框，栏里写明在操作
      // 哪一侧），Esc 或点别处取消。两侧各有一个查看器，不标出来评委不知道
      // 按键在动哪个选手的答案。
      const canvas = renderer.domElement;
      canvas.tabIndex = 0;
      const sideName = { left: "左侧", right: "右侧" }[side] || "";
      const idleHint = "点画面后可用 WASD 移动";
      const hint = el("span", "m3d-keyhint", idleHint);
      bar.prepend(hint);
      const held = new Set();
      const moveSpeed = Math.max(radius * 0.25, 1.2);  // 米/秒，按房子大小定
      canvas.addEventListener("pointerdown", () => canvas.focus({ preventScroll: true }));
      canvas.addEventListener("focus", () => {
        wrap.classList.add("m3d-active");
        hint.textContent = `正在操作${sideName}：WASD 移动 · Q/E 下降上升 · Esc 退出`;
      });
      canvas.addEventListener("blur", () => {
        held.clear();
        wrap.classList.remove("m3d-active");
        hint.textContent = idleHint;
      });
      canvas.addEventListener("keydown", (e) => {
        if (e.code === "Escape") { canvas.blur(); return; }
        if (!MOVE_KEYS.has(e.code) || e.ctrlKey || e.metaKey || e.altKey) return;
        e.preventDefault();
        e.stopPropagation();
        if (e.repeat) return;
        if (!held.size) usage.moves += 1;
        held.add(e.code);
        interacted = true;
        markSeen();
      });
      canvas.addEventListener("keyup", (e) => held.delete(e.code));
      // 换题时页面只是把这块 DOM 换掉，不会通知查看器。不自己收拾，渲染循环
      // 和 WebGL 上下文就一直留着：评过几对 3D 页面越来越卡，浏览器同时开的
      // 上下文有上限，超了会强关最早的。所以每帧先看自己还在不在页面上。
      const release = () => {
        renderer.setAnimationLoop(null);
        observer.disconnect();
        controls.dispose();
        gltf.scene.traverse((node) => {
          if (!node.isMesh) return;
          node.geometry.dispose();
          for (const m of [].concat(node.material)) {
            for (const v of Object.values(m)) if (v?.isTexture) v.dispose();
            m.dispose();
          }
        });
        scene.environment?.dispose();
        renderer.dispose();
        renderer.forceContextLoss();
      };
      renderer.domElement.addEventListener("pointerdown", () => { usage.drags += 1; });
      let lastWheel = -Infinity;
      renderer.domElement.addEventListener("wheel", () => {
        const now = performance.now();
        if (now - lastWheel > 500) usage.drags += 1;
        lastWheel = now;
      }, { passive: true });
      let lastFrame = performance.now();
      renderer.setAnimationLoop(() => {
        // 每帧最多记 250 毫秒：网页切走时帧会停，回来的第一帧不把这段空档算进去。
        const now = performance.now();
        const dt = Math.min(now - lastFrame, 250);
        lastFrame = now;
        if (!wrap.isConnected) { release(); return; }
        // 切到「效果图」标签时这一格是隐藏的，不画，也不算停留。
        if (wrap.offsetParent === null) return;
        if (document.visibilityState === "visible" && document.hasFocus()) {
          usage.ms += dt;
        }
        if (held.size) {
          const step = keyMoveDelta(THREE, camera, held,
                                    moveSpeed * dt / 1000);
          camera.position.add(step);
          controls.target.add(step);
        }
        controls.update();
        renderer.render(scene, camera);
      });
      // Loading alone is not looking: seen fires on the first camera move.
    })();

    return {
      element: wrap,
      whenSeen: (fn) => { seenFn = fn; if (seen) fn(); },
      usage: () => ({ ms: Math.round(usage.ms), drags: usage.drags, moves: usage.moves }),
    };
  },
};

// 题目里文本素材的弹窗：直接读，不让评委下载到本地再找软件打开。复用图片灯箱的外框。
function openAssetDialog(title, fill) {
  const dialog = el("dialog", "lightbox");
  dialog.setAttribute("aria-label", title);
  const body = el("div", "lightbox-body");
  const close = el("button", "lightbox-close", "×");
  close.type = "button";
  close.setAttribute("aria-label", "关闭");
  close.title = "关闭（Esc）";
  close.addEventListener("click", () => dialog.close());
  dialog.append(body, close, el("div", "lightbox-hint", title));
  dialog.addEventListener("click", (e) => {
    if (e.target === dialog || e.target === body) dialog.close();
  });
  // 移出页面后 3D 查看器的渲染循环会发现自己不在了，释放 WebGL。
  dialog.addEventListener("close", () => dialog.remove());
  document.body.append(dialog);
  dialog.showModal();
  fill(body);
  return dialog;
}

const TEXT_LIMIT = 512 * 1024;
export function openTextViewer(src, title) {
  return openAssetDialog(title, (body) => {
    const pre = el("pre", "text-view", "正在加载…");
    body.append(pre);
    (async () => {
      try {
        const res = await fetch(src);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const buf = await res.arrayBuffer();
        const text = new TextDecoder().decode(buf.slice(0, TEXT_LIMIT));
        pre.textContent = buf.byteLength > TEXT_LIMIT
          ? `${text}\n\n……文件共 ${Math.round(buf.byteLength / 1024)} KB，只显示前 512 KB`
          : text;
      } catch (e) {
        pre.textContent = `加载失败：${e.message}`;
      }
    })();
  });
}

// 题目里的 3D 素材（glb、.blend 转出的预览）直接嵌在题面下：弹窗会盖住两侧答案，没法对照着看。
// 单件家具或素材不是一整套房子，不剖切。
export function mountModelPreview(host, src) {
  return model3dViewer.mount(host, { src, defaultCut: 100 });
}

const VIEWERS = {
  shopping: { mount(host, options) { return shoppingViewer.mount(host, {...options, openImageLightbox}); } },
  video: videoViewer,
  image: imageViewer,
  model3d: model3dViewer,
};

// Forwards the whole options object rather than a named subset. The named
// subset was the bug: the multi-image change added `extraSrcs` at the call
// site, every test passed, and the extra views silently never arrived because
// this function had not been told they existed. A viewer's inputs are the
// viewer's business.
export function mountViewer(host, options) {
  const impl = VIEWERS[options.viewer];
  if (!impl) {
    placeholder(host, `No viewer registered for "${options.viewer}".`, "error");
    return null;
  }
  return impl.mount(host, options);
}

export function showPlaceholder(host, message, tone) {
  placeholder(host, message, tone);
}

export const registeredViewers = () => Object.keys(VIEWERS);
