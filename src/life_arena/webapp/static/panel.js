// Judges compare two submissions before the panel reveals model names.

const _v = new URL(import.meta.url).searchParams.get("v");
const { mountViewer, showPlaceholder, openImageLightbox, openTextViewer, mountModelPreview } = await import(
  `./viewers.js${_v ? `?v=${_v}` : ""}`
);
const { mountShoppingChecks } = await import(`./shopping_checks.js${_v ? `?v=${_v}` : ""}`);
let shoppingChecks = null;

const $ = (id) => document.getElementById(id);
const api = async (path, opts) => {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail ?? detail; } catch { /* not json */ }
    const err = new Error(detail);
    err.status = res.status;
    throw err;
  }
  return res.status === 204 ? null : res.json();
};

// 初始化、取题和概览只读请求最多等 30 秒；不自动重试，更不重发写操作。
const PANEL_READ_TIMEOUT_MS = 30_000;
async function readPanel(path) {
  const controller = new AbortController();
  let timer;
  try {
    return await Promise.race([
      api(path, { signal: controller.signal }),
      new Promise((_, reject) => {
        timer = setTimeout(() => {
          reject(new Error("请求超时（30 秒）"));
          controller.abort();
        }, PANEL_READ_TIMEOUT_MS);
      }),
    ]);
  } finally {
    clearTimeout(timer);
  }
}

const state = {
  me: null,
  booting: false,
  pairLoading: false,
  pairWaiting: true,  // 空态或尚未取题；不为明确的手动取题失败自动重试
  pairTimer: null,
  pairView: 0,       // 离开评审或隐藏页面后，旧请求不得覆盖新视图
  lastSubmission: "", // 下一题失败时仍须明确上一票已经成功，不让重试变成重投
  manageLoading: false,
  manageRefreshNeeded: false,
  pair: null,        // the pair currently on screen
  seen: new Set(),   // sides whose artifact has actually been looked at
  m3d: {},           // 当前这对每侧的 3D 查看器（点开过才有），投票时取用量
  voted: false,
  overview: null,
  boardDomain: "interior_3d",
  boardHarness: "",
  boardRequest: 0,
  boardController: null,
  boardLoadingDomain: null,
  board: null,
  statsDomain: "",   // 评委进度按域分开看
  statsWindow: "recent",
  statsRequest: 0,
  progress: null,
  roundSelection: "",  // 刷新、切换页签时保留所选批次
  roundsLoading: false,
  browse: null,        // 管理员浏览页：{tasks, domain, index, left, right}
};

// ---------------------------------------------------------------- boot

async function boot() {
  if (state.booting) return;
  state.booting = true;
  $("boot-notice").hidden = false;
  $("boot-status").className = "sub";
  $("boot-status").textContent = "正在加载评估面板…";
  $("boot-retry").hidden = true;
  $("boot-retry").disabled = true;
  for (const btn of document.querySelectorAll(".panel-tabs button")) btn.disabled = true;
  updateVoteGate();
  try {
    // 面板有自己的账号密码体系；和竞技场的 Hi 登录完全无关。
    const me = await readPanel("api/panel/auth/me");
    if (me.enabled && !me.user) {
      for (const el of document.querySelectorAll(".panel-view")) el.hidden = true;
      $("pv-login").hidden = false;
      $("boot-notice").hidden = true;
      return;
    }
    state.me = me.user;
    if (me.user) {
      $("who-am-i").textContent = me.user.display_name || me.user.username;
      $("btn-logout").hidden = false;
    }
    await refreshOverview();
    $("boot-notice").hidden = true;
    for (const btn of document.querySelectorAll(".panel-tabs button")) btn.disabled = false;
    await loadPair();
  } catch (e) {
    $("boot-status").className = "banner err";
    $("boot-status").textContent = `面板加载失败：${e.message || e.status}。请重试。`;
    $("boot-retry").hidden = false;
  } finally {
    state.booting = false;
    $("boot-retry").disabled = false;
  }
}

function bindLogin() {
  $("login-form").addEventListener("submit", async (ev) => {
    ev.preventDefault();
    const err = $("login-error");
    err.hidden = true;
    try {
      await api("api/panel/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          username: $("login-username").value,
          password: $("login-password").value,
        }),
      });
      location.reload();
    } catch (e) {
      err.textContent = e.status === 401 ? "用户名或密码不对" : `登录失败：${e.message || e.status}`;
      err.hidden = false;
    }
  });
}

function bindTabs() {
  for (const btn of document.querySelectorAll(".panel-tabs button")) {
    btn.addEventListener("click", () => showTab(btn.dataset.tab));
  }
  // Bound at boot, not per pair: the reason box and the flag live in the
  // static page, so a click that lands before the first pair renders would
  // otherwise hit an unbound control.
  $("vote-comment").addEventListener("input", updateVoteGate);
  // Skipping only makes sense once they have said the question is broken;
  // offering it unconditionally makes it the easy way past a hard call.
  $("vote-flag").addEventListener("change", () => {
    $("btn-skip").hidden = !$("vote-flag").checked;
    updateVoteGate();
  });
  $("btn-skip").addEventListener("click", skipPair);
  $("refresh-rounds").addEventListener("click", renderRounds);
  $("refresh-voter-stats").addEventListener("click", renderVoterStats);
  $("stats-window").addEventListener("change", () => {
    state.statsWindow = $("stats-window").value;
    renderVoterStats();
  });
  $("rounds-select").addEventListener("change", () => {
    state.roundSelection = $("rounds-select").value;
    drawProgress(state.progress);
  });
}

function showTab(tab) {
  if ($("pv-judge").hidden !== (tab !== "judge")) state.pairView++;
  for (const btn of document.querySelectorAll(".panel-tabs button")) {
    btn.setAttribute("aria-current", String(btn.dataset.tab === tab));
  }
  $("pv-judge").hidden = tab !== "judge";
  $("pv-board").hidden = tab !== "board";
  $("pv-browse").hidden = tab !== "browse";
  $("pv-manage").hidden = tab !== "manage";
  $("pv-progress").hidden = tab !== "progress";
  if (tab === "board") loadBoard();
  if (tab === "browse") loadBrowse();
  if (tab === "manage") {
    loadManage(); renderUsers(); renderFeedback(); renderVoterStats();
  }
  if (tab === "progress") renderRounds();
  scheduleEmptyCheck();
}

async function refreshOverview(details = false) {
  state.overview = await readPanel(`api/panel/overview${details ? "" : "?details=false"}`);
  $("tab-manage").hidden = !state.overview.is_admin;
  $("tab-browse").hidden = !state.overview.is_admin;
  $("tab-progress").hidden = !state.overview.is_admin;
}

// 时间一律按北京时间显示。库里存的是 UTC（带 +00:00），早先的写法是把
// 那个后缀切掉直接显示，等于把 UTC 当本地时间——评委下午四点投的票，
// 管理页写成上午八点。用 Asia/Shanghai 显式格式化，不看浏览器时区，
// 免得有人在别的时区打开又是另一套数字。sv-SE 的日期格式恰好是
// YYYY-MM-DD HH:mm，省一层拼装。
const _BJ = new Intl.DateTimeFormat("sv-SE", {
  timeZone: "Asia/Shanghai",
  year: "numeric", month: "2-digit", day: "2-digit",
  hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false,
});

function fmtTime(iso, { withYear = true } = {}) {
  if (!iso) return "";
  // 没带时区标记的老数据按 UTC 解释：写它的那版代码就是这么存的。
  const raw = /[Zz]|[+-]\d\d:?\d\d$/.test(iso) ? iso : `${iso}Z`;
  const d = new Date(raw);
  if (Number.isNaN(d.getTime())) return String(iso).slice(0, 16);
  return _BJ.format(d).slice(withYear ? 0 : 5, 16);
}

// Display the model name without its provider prefix.
function shortModel(m) {
  return String(m ?? "").replace(/^openai\//, "")
    .replace(/^deepseek-flash(?=$|-(?:high|max)$)/, "deepseek-v4.1-flash");
}

// 表头默认右对齐（th:not(:first-child)），文本列要显式标 txt 才对得上
// 下面的单元格。列规格在一个地方写清楚，省得表头和数据各自为政。
function buildHead(table, cols) {
  const head = table.insertRow();
  for (const c of cols) {
    const th = document.createElement("th");
    th.textContent = c.h;
    if (c.txt) th.className = "txt";
    head.append(th);
  }
}

function addCells(row, cols, values) {
  values.forEach((v, i) => {
    const cell = row.insertCell();
    if (cols[i].txt) cell.className = "txt";
    else if (i) cell.className = "num";
    cell.textContent = v == null ? "" : String(v);
  });
}

// ---------------------------------------------------------------- judging

const EMPTY_CHECK_MS = 30_000;
let emptyCheckDelay = EMPTY_CHECK_MS;

function judgeActive() {
  return document.visibilityState === "visible" && !$("pv-judge").hidden;
}

function scheduleEmptyCheck() {
  clearTimeout(state.pairTimer);
  state.pairTimer = null;
  if (state.overview && state.pairWaiting && !state.pairLoading && judgeActive()) {
    state.pairTimer = setTimeout(() => loadPair({ automatic: true }), emptyCheckDelay);
  }
}

document.addEventListener("visibilitychange", () => {
  state.pairView++;
  scheduleEmptyCheck();
});

async function loadPair({ automatic = false } = {}) {
  if (state.pairLoading) return;
  if (!judgeActive()) {
    state.pairWaiting = true;
    return;
  }
  clearTimeout(state.pairTimer);
  const view = state.pairView;
  state.pairLoading = true;
  state.pairWaiting = false;
  state.pair = null;
  $("pv-judge").setAttribute("aria-busy", "true");
  if (!automatic) {
    $("pair-notice").hidden = false;
    $("pair-status").className = "sub";
    $("pair-status").textContent = `${state.lastSubmission}正在取下一对，请稍候…`;
  }
  $("pair-retry").hidden = true;
  $("pair-retry").disabled = true;
  $("next-pair").hidden = true;
  $("next-pair").disabled = true;
  $("reveal").hidden = true;
  $("reveal").replaceChildren();
  shoppingChecks?.destroy();
  shoppingChecks = null;
  if (!automatic) $("judge-done").hidden = true;
  for (const media of document.querySelectorAll("#pv-judge video, #pv-judge audio")) media.pause();
  for (const selector of [".stage", ".votebar", ".brief-strip"]) {
    document.querySelector(selector).hidden = true;
  }
  updateVoteGate();
  try {
    // 超时会结束这次等待；即使旧响应迟到，也不会进入下面的渲染。
    const data = await readPanel("api/panel/next");
    if (view !== state.pairView || !judgeActive()) {
      state.pairWaiting = true;
      return;
    }
    emptyCheckDelay = EMPTY_CHECK_MS;
    // 展示真实提交与本次窗口，不把尚未领取的池容量显示为个人欠额。
    const tally = `累计已评 ${data.voted} 张` +
      (data.skipped > 0 ? ` · 累计跳过 ${data.skipped} 张` : "");
    if (data.done) {
      state.pairWaiting = true;
      $("done-tally").textContent = `${tally}。当前暂无可领取任务，停留在此页将自动检查新任务。`;
      $("judge-done").hidden = false;
      $("progress").textContent = "";
    } else {
      $("judge-done").hidden = true;
      state.pair = data;
      state.seen = new Set();
      state.m3d = {};
      state.voted = false;
      // Stamped when the pair appears, sent with the vote: a three-second
      // judgement and a three-minute one are not the same evidence.
      state.shownAt = Date.now();
      const held = data.in_hand === undefined
        ? `当前 1 张 · 预加载 ${data.upcoming.length} 张`
        : `当前在手 ${data.in_hand} 张（含预加载）`;
      $("progress").textContent = `${tally} · ${held} · 提交后继续领取`;
      $("judge-seq").textContent = `#${data.task.seq} · ${data.task.domain}`;
      $("judge-brief").textContent = data.task.brief;
      renderInputAssets(data.task);
      renderPhotoGalleryHint(data.task, [data.left, data.right], "judge-photo-hint");
      $("vote-prompt").textContent = "两边都看完再投。";
      $("vote-comment").value = "";
      $("vote-flag").checked = false;
      $("btn-skip").hidden = true;
      if (data.left.artifact?.viewer === "shopping" || data.task.domain.startsWith("shopping")) {
        const box = $("vote-comment");
        shoppingChecks = mountShoppingChecks({
          pair: data, api,
          onReason: (text) => {
            box.value = box.value.trim() ? `${box.value.trim()}；${text}` : text;
            updateVoteGate();
          },
        });
      }
      const shown = [];
      for (const side of ["left", "right"]) {
        $(`who-${side}`).textContent = "";
        $(`stats-${side}`).textContent = "投票后揭晓";
        shown.push(mountSide(side, data[side], data.task.domain));
      }
      for (const selector of [".stage", ".votebar", ".brief-strip"]) {
        document.querySelector(selector).hidden = false;
      }
      // 这一对的画面先出来，再给后面的题预下载，不和它抢带宽。
      Promise.all(shown.map(mediaReady)).then(() => {
        if (state.pair === data) startPrefetch(data);
      });
    }
    state.lastSubmission = "";
    $("pair-notice").hidden = true;
  } catch (e) {
    if (view !== state.pairView || !judgeActive()) {
      state.pairWaiting = true;
      return;
    }
    state.pair = null;
    state.pairWaiting = automatic;
    emptyCheckDelay = automatic ? 60_000 : EMPTY_CHECK_MS;
    $("pair-notice").hidden = false;
    $("pair-status").className = "banner err";
    $("pair-status").textContent = automatic
      ? `检查新任务失败：${e.message || e.status}。稍后自动重试，也可手动重试。`
      : `${state.lastSubmission}取下一对失败：${e.message || e.status}。请重试。`;
    $("pair-retry").hidden = false;
  } finally {
    state.pairLoading = false;
    $("pv-judge").setAttribute("aria-busy", "false");
    $("pair-retry").disabled = false;
    $("next-pair").disabled = false;
    updateVoteGate();
    scheduleEmptyCheck();
  }
}

// ---------------------------------------------------------------- prefetch

// 评委看这一对时，把后面两对先下进浏览器缓存，轮到时直接出。一次只下一个
// 文件，按这个顺序：
//   1. 这一对的 3D 模型——它最大，又是评委眼下最可能点开的；
//   2. 后面两对投票前必看的：题目图片、视频或效果图；
//   3. 后面两对的 3D 模型。
// 超过上限的主成品不下：几百 MB 的长片评委只会拖着看几段，边播边下就够。
const PREFETCH_MAX_BYTES = 200 * 1024 * 1024;
const prefetch = { queue: [], fetched: new Set(), running: false };

function mediaReady(el) {
  const isImg = el instanceof HTMLImageElement;
  if (!isImg && !(el instanceof HTMLVideoElement)) return Promise.resolve();
  if (isImg ? el.complete : el.readyState >= 2) return Promise.resolve();
  return new Promise((resolve) => {
    for (const ev of ["load", "loadeddata", "error"]) {
      el.addEventListener(ev, resolve, { once: true });
    }
  });
}

function startPrefetch(pair) {
  const base = (run) => `api/panel/runs/${run.run_id}`;
  // 只有 3D 没有效果图的一侧会直接进 3D，模型就是必看的。
  const onlyModel = (run) => !run.has_artifact && run.has_model3d;
  const mustSee = (run) => [
    ...(run.has_artifact && !(run.artifact_bytes > PREFETCH_MAX_BYTES)
      ? [`${base(run)}/artifact`] : []),
    ...Array.from({ length: Number(run.extra_artifacts || 0) },
      (_, i) => `${base(run)}/artifact/${i}`),
    ...(onlyModel(run) ? [`${base(run)}/model3d`] : []),
  ];
  const optionalModel = (run) =>
    run.has_artifact && run.has_model3d ? [`${base(run)}/model3d`] : [];
  const inputImages = (task) => (task.input_assets || [])
    .filter((a) => IMAGE_NAME.test(a.name || ""))
    .map((a) => `api/panel/tasks/${task.task_id}/input/${a.index}`);
  const sides = (p) => [p.left, p.right];
  const ahead = pair.upcoming || [];
  prefetch.queue = [
    ...sides(pair).flatMap(optionalModel),
    ...ahead.flatMap((p) => [...inputImages(p.task), ...sides(p).flatMap(mustSee)]),
    ...ahead.flatMap((p) => sides(p).flatMap(optionalModel)),
  ];
  pumpPrefetch();
}

async function pumpPrefetch() {
  if (prefetch.running) return;
  prefetch.running = true;
  try {
    while (prefetch.queue.length) {
      const url = prefetch.queue.shift();
      if (prefetch.fetched.has(url)) continue;
      prefetch.fetched.add(url);
      try {
        const res = await fetch(url);
        // 读完才算进了缓存。一块块读掉，不把几十 MB 攒在内存里。
        const reader = res.body?.getReader();
        while (reader && !(await reader.read()).done) { /* drain */ }
      } catch {
        // 预下载失败不影响评题：轮到这一对时照常现下。
      }
    }
  } finally {
    prefetch.running = false;
  }
}

const IMAGE_NAME = /\.(png|jpe?g|webp|gif|bmp|tiff?)$/i;
// 能在页面里直接读的文本素材（清单、材质定义、说明），点开看，不下载。
const TEXT_NAME = /\.(txt|md|json|jsonl|csv|tsv|ya?ml|toml|xml|mtlx|log)$/i;
// 同一目录的素材超过这么多个就先收起：有的 3D 题带着四五百张材质贴图，
// 全铺开题面就被挤没了。收起的目录点开才建内容，图片不会提前下载。
const FOLD_AT = 12;

function inputAssetItem(task, a) {
  const url = `api/panel/tasks/${task.task_id}/input/${a.index}`;
  const name = a.name || "素材";
  const label = name.slice(name.lastIndexOf("/") + 1);
  if (IMAGE_NAME.test(name)) {
    // 按钮不是链接：端点带 Content-Disposition: attachment，<a> 会触发下载
    // 而不是放大。点开走灯箱。
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "input-thumb";
    btn.title = name;
    const img = document.createElement("img");
    img.src = url;
    img.loading = "lazy";
    img.alt = name;
    btn.append(img);
    btn.addEventListener("click", () => openImageLightbox([url], 0, name));
    return btn;
  }
  const opener = (text, open) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "input-file";
    btn.title = name;
    btn.textContent = text;
    btn.addEventListener("click", open);
    return btn;
  };
  if (TEXT_NAME.test(name)) return opener(label, () => openTextViewer(url, name));
  const model = /\.glb$/i.test(name) ? url : /\.blend$/i.test(name) && a.preview ? `${url}/preview` : null;
  if (model) {
    const box = document.createElement("div");
    box.className = "input-model";
    const cap = document.createElement("div");
    cap.className = "input-model-cap";
    cap.textContent = model === url ? name : `${name}（由 .blend 转成的预览）`;
    const view = document.createElement("div");
    view.className = "input-model-view";
    box.append(cap, view);
    mountModelPreview(view, model);
    return box;
  }
  const link = document.createElement("a");
  link.href = url;
  link.target = "_blank";
  link.rel = "noopener";
  link.className = "input-file";
  link.title = name;
  link.textContent = label;
  return link;
}

function renderInputAssets(task, hostId = "judge-assets") {
  const host = $(hostId);
  if (!host) return;
  const assets = task.input_assets ?? [];
  host.replaceChildren();
  host.hidden = !assets.length;
  if (!assets.length) return;
  const cap = document.createElement("span");
  cap.className = "input-cap";
  cap.textContent = "题目素材";
  host.append(cap);
  // 顶层文件直接列；子目录各收成一组，标出文件数。
  const dirs = new Map();
  for (const a of assets) {
    const name = a.name || "";
    const cut = name.lastIndexOf("/");
    if (cut < 0) {
      host.append(inputAssetItem(task, a));
      continue;
    }
    const dir = name.slice(0, cut);
    if (!dirs.has(dir)) dirs.set(dir, []);
    dirs.get(dir).push(a);
  }
  for (const [dir, items] of dirs) {
    const box = document.createElement("details");
    box.className = "input-dir";
    const summary = document.createElement("summary");
    summary.textContent = `${dir}（${items.length} 个文件）`;
    const list = document.createElement("div");
    list.className = "input-dir-items";
    const fill = () => {
      if (list.childElementCount) return;
      for (const a of items) list.append(inputAssetItem(task, a));
    };
    box.addEventListener("toggle", () => { if (box.open) fill(); });
    box.append(summary, list);
    if (items.length <= FOLD_AT) {
      fill();
      box.open = true;
    }
    host.append(box);
  }
}

function renderPhotoGalleryHint(task, runs, hostId) {
  const domain = (state.overview?.domains || []).find((d) => d.key === task.domain);
  const hint = $(hostId);
  hint.hidden = !(domain?.task_template === "photo_edit"
    && runs.some((run) => run?.has_artifact && run.extra_artifacts > 0));
  hint.textContent = hint.hidden ? "" :
    "原图在上方「题目素材」中，点击可放大；成图在下方缩略图中按原图顺序查看，拼图（如有）在最后。";
}

// ``prefix`` 让浏览页复用这套渲染（它的元素 id 前面多一个 b），``gate`` 关掉
// 「看过才能投」的记账——浏览页没有投票，记了反而会把评题页的闸门顶开。
// 返回主画面元素（图或视频），评题页等它出来再开始预下载。
function mountSide(side, run, domainKey, { prefix = "", gate = true } = {}) {
  const pair = state.pair;
  const seen = () => {
    if (gate && state.pair === pair) { state.seen.add(side); updateVoteGate(); }
  };
  const host = $(`${prefix}viewer-${side}`);
  const base = `api/panel/runs/${run.run_id}`;
  // 三态，不是两态。装修域里有一类 run 建出了场景却没渲出效果图（预算用尽
  // 居多）：说它"已完成"是假的，可只给评委一块灰占位符同样是假的——模型
  // 确实交了东西，只是缺那张图。两种假话里选第三个说法。
  const partial = !run.has_artifact && run.has_model3d;
  $(`${prefix}state-${side}`).textContent =
    run.status === "done" ? "已完成" : partial ? "交付欠缺" : "未交付";
  if (!run.has_artifact && !run.has_model3d) {
    // A contestant that delivered nothing is judged on exactly that.
    showPlaceholder(host, run.failure || "这一侧没有成品。");
    seen();
    return;
  }
  if (partial) {
    // 直接进 3D，不要标签页：只有一样东西可看，标签页是空架子。
    host.replaceChildren();
    const note = document.createElement("p");
    note.className = "viewer-note";
    note.textContent =
      "这一侧没有交出效果图——题目要求的成品缺了一件。它交付的 3D 文件在下面，"
      + "可以拖动自己转着看。但「没渲出图」要算进你的判断：按交付不完整扣分。";
    const pane = document.createElement("div");
    pane.className = "viewer-pane";
    host.append(note, pane);
    const only3d = mountViewer(pane, {
      viewer: "model3d", src: `${base}/model3d`, side,
    });
    if (gate) state.m3d[side] = only3d;
    if (only3d?.whenSeen) {
      only3d.whenSeen(seen);
    } else {
      // 装不出来也不能把评委锁死在投票按钮外面，同 error 那条的理由。
      seen();
    }
    // 模型下不来、解析不了同样是装不出来，查看器会在自己的元素上发 error。
    only3d?.element?.addEventListener("error", seen, { once: true });
    return;
  }
  const domain = (state.overview?.domains || []).find((d) => d.key === domainKey);
  // The whole options object, not a named subset. An interior deliverable is
  // final.png plus several view_*.png plus a glb; a judge handed only the
  // hero is judging a photograph rather than a design, which is exactly what
  // this page did until the run row could store the other files at all.
  const galleryOptions = {
    viewer: domain?.artifact?.viewer || "video",
    src: `${base}/artifact`,
    extraSrcs: Array.from(
      { length: Number(run.extra_artifacts || 0) },
      (_, i) => `${base}/artifact/${i}`,
    ),
    motionSrc: run.has_motion ? `${base}/motion` : null,
    side,
  };
  let v;
  if (run.has_model3d) {
    // Load 3D only when selected. Viewing the stills is enough to vote.
    host.replaceChildren();
    const tabs = document.createElement("div");
    tabs.className = "viewer-tabs";
    const paneGallery = document.createElement("div");
    paneGallery.className = "viewer-pane";
    const pane3d = document.createElement("div");
    pane3d.className = "viewer-pane";
    pane3d.hidden = true;
    let mounted3d = false;
    const mkTab = (label, pane, other, lazy) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "viewer-tab";
      b.textContent = label;
      b.addEventListener("click", () => {
        pane.hidden = false; other.hidden = true;
        tabs.querySelectorAll(".viewer-tab").forEach(
          (x) => x.setAttribute("aria-current", String(x === b)));
        if (lazy && !mounted3d) {
          mounted3d = true;
          const v3d = mountViewer(pane3d, { viewer: "model3d", src: `${base}/model3d`, side });
          if (gate) state.m3d[side] = v3d;
        }
      });
      tabs.append(b);
      return b;
    };
    const tabG = mkTab("效果图", paneGallery, pane3d, false);
    mkTab("3D 空间", pane3d, paneGallery, true);
    tabG.setAttribute("aria-current", "true");
    host.append(tabs, paneGallery, pane3d);
    v = mountViewer(paneGallery, galleryOptions);
  } else {
    v = mountViewer(host, galleryOptions);
  }
  if (v?.whenSeen) {
    v.whenSeen(seen);
  } else {
    v?.element?.addEventListener("play", seen, { once: true });
  }
  // A file that will not play must not lock the judge out of the vote: the
  // gate exists to stop blind voting, not to punish a broken artifact.
  v?.element?.addEventListener("error", seen, { once: true });
  return v?.element;
}

// 每侧在 3D 里待了多久、拖了几次，跟票一起交。只有带 3D 文件的一侧才有，
// 没点开过就是 0；没有 3D 的一侧不交。
function m3dUsage() {
  const out = {};
  for (const side of ["left", "right"]) {
    if (!state.pair?.[side]?.has_model3d) continue;
    out[side] = state.m3d[side]?.usage?.() ?? { ms: 0, drags: 0, moves: 0 };
  }
  return out;
}

const MIN_COMMENT = 4;

function updateVoteGate() {
  const pending = ["left", "right"].filter((s) => !state.seen.has(s));
  const reason = ($("vote-comment")?.value || "").trim();
  const ready = pending.length === 0 && reason.length >= MIN_COMMENT;
  const blocked = !state.pair || state.pairLoading || state.voted;
  $("vote-comment").disabled = blocked;
  $("vote-flag").disabled = blocked;
  // A skip needs the reason, not the viewing: the point of skipping is that
  // the question cannot be answered from the material at all.
  const skip = $("btn-skip");
  if (skip) skip.disabled = reason.length < MIN_COMMENT || blocked;
  for (const btn of document.querySelectorAll(".votes button[data-choice]")) {
    btn.disabled = !ready || blocked;
  }
  if (blocked) return;
  if (ready) {
    $("vote-prompt").textContent = "你的判断：";
    return;
  }
  // 勾了「题目有问题」是想跳过，而跳过只要理由、不用等成品出来。不说这句，
  // 评委看着灰掉的跳过按钮和「先播放」的提示，不知道还差什么。
  if ($("vote-flag").checked && reason.length < MIN_COMMENT) {
    $("vote-prompt").textContent = `写一句理由（至少 ${MIN_COMMENT} 个字）就能跳过这一对。`;
    return;
  }
  // Name the side that is still waiting. "两边都看完再投" next to a panel
  // that says "未交付" reads as a broken button: there is nothing to watch
  // on that side, so the judge cannot tell what the gate still wants.
  if (pending.length) {
    const label = pending.map((s) => (s === "left" ? "左边" : "右边")).join("和");
    $("vote-prompt").textContent = `先播放${label}的成品，看过才能投。`;
    return;
  }
  $("vote-prompt").textContent = "写一句理由再投——评估任务要求每票都有依据。";
}

async function castVote(choice) {
  if (!state.pair || state.pairLoading || state.voted) return;
  state.voted = true;
  updateVoteGate();
  let result;
  try {
    await shoppingChecks?.flush();
    result = await api("api/panel/vote", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        assignment_id: state.pair.assignment_id,
        choice,
        comment: $("vote-comment").value,
        task_flagged: $("vote-flag").checked,
        dwell_ms: state.shownAt ? Date.now() - state.shownAt : 0,
        m3d: m3dUsage(),
      }),
    });
  } catch (e) {
    state.voted = false;
    updateVoteGate();
    $("vote-prompt").textContent = `投票失败：${e.message}`;
    return;
  }
  shoppingChecks?.lock();
  reveal(result, choice);
}

function reveal(result, choice) {
  state.lastSubmission = "上一票已记录。";
  $("vote-prompt").textContent = "已记录。";
  $("vote-comment").disabled = true;
  for (const side of ["left", "right"]) {
    const r = result[side];
    $(`who-${side}`).textContent = `${shortModel(r.model)} · ${r.harness}`;
    const s = r.stats || {};
    const rewards = r.rewards || {};
    const passed = Object.values(rewards).filter((v) => v === 1.0).length;
    const bits = [];
    if (Object.keys(rewards).length) bits.push(`判据 ${passed}/${Object.keys(rewards).length}`);
    if (s.steps != null) bits.push(`${s.steps} 步`);
    if (s.elapsed_sec != null) bits.push(`${Math.round(s.elapsed_sec / 60)} 分`);
    if (r.outcome) bits.push(r.outcome);
    $(`stats-${side}`).textContent = bits.join(" · ") || "—";
  }
  $("next-pair").hidden = false;
  $("next-pair").focus();
}

for (const btn of document.querySelectorAll(".votes button[data-choice]")) {
  btn.addEventListener("click", () => castVote(btn.dataset.choice));
}
$("next-pair").addEventListener("click", loadPair);

// ---------------------------------------------------------------- board

async function loadBoard() {
  const domain = state.boardDomain;
  if (state.boardLoadingDomain === domain) return;
  const request = ++state.boardRequest;
  state.boardController?.abort();
  const controller = new AbortController();
  state.boardController = controller;
  state.boardLoadingDomain = domain;
  let label = state.overview?.domains.find((d) => d.key === domain)?.label || domain;
  const status = $("board-status");
  const harness = $("board-harness");
  $("board-title").textContent = `${label} · 榜单`;
  $("board").hidden = true;
  $("board-note").hidden = true;
  $("pv-board").setAttribute("aria-busy", "true");
  $("refresh-board").disabled = true;
  harness.disabled = true;
  status.className = "sub sub-tight";
  status.textContent = `正在加载${label}…`;
  status.hidden = false;
  try {
    if (!state.overview) await refreshOverview();
    if (request !== state.boardRequest) return;
    label = state.overview.domains.find((d) => d.key === domain)?.label || domain;
    $("board-title").textContent = `${label} · 榜单`;
    status.textContent = `正在加载${label}…`;
    const wrap = $("board-domains");
    wrap.replaceChildren();
    for (const d of state.overview.domains) {
      const btn = document.createElement("button");
      btn.className = "ghost";
      btn.textContent = d.label || d.key;
      btn.setAttribute("aria-current", String(domain === d.key));
      btn.addEventListener("click", () => {
        if (state.boardDomain === d.key) return;
        state.boardDomain = d.key;
        loadBoard();
      });
      wrap.append(btn);
    }
    const data = await api(
      `api/panel/leaderboard${domain ? `?domain=${encodeURIComponent(domain)}` : ""}`,
      { signal: controller.signal }
    );
    if (request !== state.boardRequest) return;
    state.board = data;
    const choices = [...new Set(data.rows.map((row) => row.harness))].sort();
    if (!choices.includes(state.boardHarness)) state.boardHarness = "";
    harness.replaceChildren();
    for (const value of ["", ...choices]) {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = value || "全部 harness";
      harness.append(option);
    }
    harness.value = state.boardHarness;
    harness.disabled = choices.length === 0;
    renderBoard();
    $("board").hidden = false;
    $("board-note").hidden = false;
    status.hidden = true;
  } catch (e) {
    if (request !== state.boardRequest) return;
    status.className = "banner err";
    status.textContent = `加载${label}失败：${e.message || e.status}。请点击“刷新”重试。`;
  } finally {
    if (request === state.boardRequest) {
      $("pv-board").setAttribute("aria-busy", "false");
      $("refresh-board").disabled = false;
      state.boardController = null;
      state.boardLoadingDomain = null;
    }
  }
}

$("refresh-board").addEventListener("click", loadBoard);

$("board-harness").addEventListener("change", () => {
  state.boardHarness = $("board-harness").value;
  renderBoard();
});

function renderBoard() {
  const data = state.board;
  $("board-note").textContent =
    `题库 ${data.tasks} 题 · 共 ${data.total_votes} 票 · ± 为 95% 置信区间；` +
    `名次发灰 = 与上一名的区间重叠，还分不出高下` +
    (state.boardHarness ? `；仅筛选展示，按筛选结果编号；评分与置信区间沿用本领域全榜` : "");
  const table = $("board");
  table.replaceChildren();
  const BOARD_COLS = [{ h: "#" }, { h: "选手", txt: true }, { h: "评分" }];
  buildHead(table, BOARD_COLS);
  const rows = data.rows.filter((row) => !state.boardHarness || row.harness === state.boardHarness);
  rows.forEach((row, i) => {
    const tr = table.insertRow();
    const prev = rows[i - 1];
    // A rank is a claim of order; grey it out when the fit cannot back it.
    const undecided = prev && prev.rating != null && row.rating != null
      && (prev.rating - row.rating) <= (prev.ci95 + row.ci95);
    const rank = tr.insertCell();
    rank.textContent = String(i + 1);
    if (undecided) {
      rank.style.opacity = "0.35";
      rank.title = "与上一名的差距在置信区间内，名次未定";
    }
    const who = tr.insertCell();
    who.className = "txt";
    who.textContent = `${shortModel(row.model)} · ${row.harness}`;
    const score = tr.insertCell();
    score.className = "num";
    if (row.rating == null) {
      score.textContent = "—（还没有票）";
      score.style.opacity = "0.5";
    } else {
      score.textContent = `${row.rating} ± ${row.ci95}`;
      score.title = `${row.votes} 票 · 胜${row.wins} 负${row.losses} 平${row.ties}` +
        ` · 跑完 ${row.done}/${row.tasks}`;
    }
  });
}

// ---------------------------------------------------------------- manage

async function loadManage(afterRetire = false) {
  if (state.manageLoading) {
    if (afterRetire) state.manageRefreshNeeded = true;
    return;
  }
  state.manageLoading = true;
  $("manage-notice").hidden = false;
  $("manage-status").className = "sub";
  $("manage-status").textContent = "正在加载参赛名单和题库…";
  $("manage-retry").hidden = true;
  $("manage-retry").disabled = true;
  $("contestants").hidden = true;
  $("task-list").hidden = true;
  try {
    await refreshOverview(true);
    if (state.manageRefreshNeeded) return; // 读期间又有退役成功，这份响应不能再展示。
    renderManage();
    $("contestants").hidden = false;
    $("task-list").hidden = false;
    $("manage-notice").hidden = true;
  } catch (e) {
    $("manage-status").className = "banner err";
    $("manage-status").textContent = `参赛名单和题库加载失败：${e.message || e.status}。请重试。`;
    $("manage-retry").hidden = false;
  } finally {
    state.manageLoading = false;
    $("manage-retry").disabled = false;
    if (state.manageRefreshNeeded) {
      // 合并并发退役所需的刷新；普通重复点击和读取失败都不自行追加请求。
      state.manageRefreshNeeded = false;
      await loadManage();
    }
  }
}

function renderManage() {
  const o = state.overview;
  if (!o) return;

  const table = $("contestants");
  table.replaceChildren();
  const ROSTER_COLS = [
    { h: "模型", txt: true }, { h: "harness", txt: true },
    { h: "完成" }, { h: "失败" }, { h: "排队/在跑" },
  ];
  buildHead(table, ROSTER_COLS);
  for (const c of o.contestants) {
    addCells(table.insertRow(), ROSTER_COLS,
             [shortModel(c.model), c.harness, c.done, c.failed,
              c.queued + c.running]);
  }

  const list = $("task-list");
  list.replaceChildren();
  // 现役题置顶；退役的收进折叠区——它们是历史记录，不该天天占屏幕。
  const alive = o.tasks.filter((t) => !t.retired);
  const retired = o.tasks.filter((t) => t.retired);
  let retiredBox = null;
  if (retired.length) {
    retiredBox = document.createElement("details");
    const cap = document.createElement("summary");
    cap.textContent = `已退役 ${retired.length} 道（点开查看）`;
    cap.style.cssText = "cursor:pointer;color:var(--muted,#888);margin:8px 0";
    retiredBox.append(cap);
  }
  for (const t of [...alive, ...retired]) {
    const card = document.createElement("div");
    card.className = "card";
    const title = document.createElement("div");
    title.innerHTML = `<strong>#${t.seq} · ${t.domain}</strong>` +
      (t.retired ? "（已退役）" : "");
    const brief = document.createElement("div");
    brief.className = "sub";
    brief.textContent = t.brief.length > 160 ? t.brief.slice(0, 160) + "…" : t.brief;
    const chips = document.createElement("div");
    for (const run of t.runs) {
      const chip = document.createElement("span");
      chip.className = "run-chip mono";
      chip.dataset.status = run.status;
      chip.title = run.detail || run.outcome || run.status;
      chip.textContent = `${shortModel(run.model)}·${run.harness}: ${run.status}`;
      chips.append(chip);
    }
    card.append(title, brief, chips);
    if (t.retired && retiredBox) {
      retiredBox.append(card);
    }
    if (!t.retired) {
      const retire = document.createElement("button");
      retire.className = "ghost";
      retire.textContent = "退役这道题";
      retire.addEventListener("click", async () => {
        if (!confirm("退役后它和它的票都退出榜单（记录保留）。确定？")) return;
        retire.disabled = true;
        try {
          await api(`api/panel/tasks/${t.task_id}`, { method: "DELETE" });
        } catch (e) {
          alert(`退役失败：${e.message || e.status}`);
          retire.disabled = false;
          return;
        }
        await loadManage(true);
      });
      card.append(retire);
    }
    if (!t.retired) list.append(card);
  }
  if (retiredBox) list.append(retiredBox);
}

// 重试初始化时不重复注册事件，避免一次点击发出多次请求。
bindTabs();
bindLogin();
$("boot-retry").addEventListener("click", boot);
$("pair-retry").addEventListener("click", loadPair);
$("manage-retry").addEventListener("click", () => loadManage());
$("btn-logout").addEventListener("click", async () => {
  await api("api/panel/auth/logout", { method: "POST" });
  location.reload();
});
boot();


// ------------------------------------------------------------- user admin

async function renderUsers() {
  const card = $("panel-users-card");
  let data;
  try {
    data = await api("api/panel/users");
  } catch (e) {
    card.hidden = true;   // 非管理员或未启用
    return;
  }
  card.hidden = false;
  const list = $("user-list");
  list.innerHTML = "";
  for (const u of data.users) {
    const row = document.createElement("div");
    row.className = "row";
    row.style.cssText = "gap:8px;align-items:center;padding:4px 0";
    row.innerHTML = `<span style="min-width:10em">${u.display_name || u.username}` +
      ` <span class="sub">@${u.username}${u.role === "admin" ? " · 管理员" : ""}` +
      `${u.active ? "" : " · 已停用"}</span></span>`;
    const reset = document.createElement("button");
    reset.className = "ghost"; reset.type = "button"; reset.textContent = "重置密码";
    reset.addEventListener("click", async () => {
      const r = await api(`api/panel/users/${u.user_id}/password`, { method: "POST" });
      const made = $("user-made");
      made.textContent = `@${u.username} 新密码：${r.password}（只显示这一次）`;
      made.hidden = false;
    });
    const toggle = document.createElement("button");
    toggle.className = "ghost"; toggle.type = "button";
    toggle.textContent = u.active ? "停用" : "启用";
    toggle.addEventListener("click", async () => {
      await api(`api/panel/users/${u.user_id}/active`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ active: !u.active }),
      });
      renderUsers();
    });
    const rank = document.createElement("button");
    rank.className = "ghost"; rank.type = "button";
    rank.textContent = u.role === "admin" ? "降为评估员" : "设为管理员";
    rank.addEventListener("click", async () => {
      await api(`api/panel/users/${u.user_id}/role`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          role: u.role === "admin" ? "evaluator" : "admin",
        }),
      });
      renderUsers();
    });
    row.append(reset, toggle, rank);
    list.append(row);
  }
  const form = $("user-add");
  if (!form.dataset.bound) {
    form.dataset.bound = "1";
    form.addEventListener("submit", async (ev) => {
      ev.preventDefault();
      try {
        const r = await api("api/panel/users", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            username: $("new-username").value,
            display_name: $("new-display").value,
            role: $("new-role").value,
          }),
        });
        const made = $("user-made");
        made.textContent = `@${r.user.username} 初始密码：${r.password}（只显示这一次，发给本人）`;
        made.hidden = false;
        form.reset();
        renderUsers();
      } catch (e) {
        alert(`开号失败：${e.message || e.status}`);
      }
    });
  }
}


// -------------------------------------------------------- rounds

const domainName = (key) => state.overview.domains.find((d) => d.key === key).label;

function pbar(done, total) {
  const bar = document.createElement("div");
  bar.className = "pbar";
  const fill = document.createElement("i");
  fill.style.width = `${total ? (100 * done) / total : 0}%`;
  bar.append(fill);
  bar.title = `${done}/${total}`;
  return bar;
}

const pct = (done, total) => `${total ? Math.round((1000 * done) / total) / 10 : 0}%`;

function roundNote(text) {
  const note = document.createElement("div");
  note.className = "sub";
  note.textContent = text;
  return note;
}

function roundTable(table) {
  const wrap = document.createElement("div");
  wrap.className = "round-table";
  wrap.append(table);
  return wrap;
}

function roundPeople(lists) {
  const table = document.createElement("table");
  buildHead(table, [
    { h: "评委", txt: true }, { h: "已处理" }, { h: "已评" }, { h: "跳过" }, { h: "当前在手" },
  ]);
  // 没有个人配额，按真实已处理量升序；仅保留历史记录的人放最后。
  for (const n of lists.slice().sort((a, b) => Number(!a.rows) - Number(!b.rows) || a.done - b.done)) {
    const row = table.insertRow();
    const who = row.insertCell();
    who.textContent = n.name + (n.active === false ? " · 已停用" : "");
    who.title = n.username ? `@${n.username}` : `账号未找到 · ${n.reviewer_id}`;
    for (const v of [n.done, n.voted, n.skipped, n.in_hand]) {
      const cell = row.insertCell();
      cell.className = "num";
      cell.textContent = v;
    }
    row.lastElementChild.title = "已领取及预加载的未提交任务，不含尚未领取的共享池任务";
  }
  return roundTable(table);
}

function renderProgressScope(scope, batch = null, mode = "round") {
  const overall = mode === "all";
  const historical = mode === "unassigned";
  const n = batch || scope;
  const section = document.createElement("section");
  section.className = "round-selected";
  section.dataset.roundId = overall || historical ? "" : scope.round_id;
  section.dataset.batchVersion = batch ? String(batch.version) : "";
  const head = document.createElement("div");
  head.className = "round-head";
  const title = document.createElement("strong");
  title.textContent = overall ? "全部轮次 · 总览" : historical ? "历史提交（未关联批次）"
    : batch ? batch.name : `${scope.round_id} · 第 ${scope.plan_versions} 版`;
  const sum = document.createElement("span");
  sum.className = "sub";
  const submitted = n.lists.filter((p) => p.done > 0).length;
  sum.textContent = `${overall || historical ? "已处理" : "已完成"} ${n.done} / ${n.rows} 张（${pct(n.done, n.rows)}）· ` +
    `剩余 ${n.remaining} 张 · 已提交 ${submitted} 人 · 记录人数 ${n.reviewers} 人`;
  head.append(title, sum);
  section.append(head);
  if (batch) section.append(roundNote(`${fmtTime(batch.published_at)}（北京时间）`));
  if (overall) section.append(roundNote(
    "已处理统计真实现存票，包含已关闭轮次、已撤回任务和未关联批次的历史提交；跳过计入已处理，已停用评委仍保留已有工作记录。全局工作量（进度分母）= 已处理 + 当前剩余；剩余仅含开放轮次中未撤回的有效待办。个人不设预定工作量，当前在手仅含已领取及预加载任务。"));
  if (historical) section.append(roundNote(
    "这里只展示未关联批次的已有历史票，已计入总览；没有新增或重新分配任务，当前剩余为 0。"));
  section.append(pbar(n.done, n.rows));

  const domains = new Map();
  for (const g of n.groups) {
    if (!domains.has(g.domain)) domains.set(g.domain, { domain: g.domain, done: 0, rows: 0, skipped: 0, remaining: 0 });
    const total = domains.get(g.domain);
    total.done += g.done;
    total.rows += g.rows;
    total.skipped += g.skipped;
    total.remaining += g.remaining;
  }
  const groups = document.createElement("table");
  buildHead(groups, [
    { h: "领域", txt: true }, { h: "已完成" }, { h: "跳过" }, { h: "剩余" }, { h: "进度" },
  ]);
  const domainOrder = new Map(state.overview.domains.map((d, i) => [d.key, i]));
  for (const g of [...domains.values()].sort(
    (a, b) => domainOrder.get(a.domain) - domainOrder.get(b.domain))) {
    const row = groups.insertRow();
    row.insertCell().textContent = domainName(g.domain);
    const done = row.insertCell();
    done.className = "num";
    done.textContent = `${g.done} / ${g.rows}（${pct(g.done, g.rows)}）`;
    const skipped = row.insertCell();
    skipped.className = "num";
    skipped.textContent = g.skipped;
    const remaining = row.insertCell();
    remaining.className = "num";
    remaining.textContent = g.remaining;
    row.insertCell().append(pbar(g.done, g.rows));
  }
  section.append(roundTable(groups), roundPeople(n.lists));
  if (historical) return section;

  const details = document.createElement("div");
  details.className = "round-details";
  details.append(roundNote(`原始分配 ${n.created - n.repaired} · 已撤回 ${n.retired}`),
    roundNote(`自动补位：已替换 ${n.repaired} 条 · 未补足 ${n.blocked_repeat} 条。`));
  if (n.blocked_repeat) details.append(roundNote(
    `${n.blocked_repeat} 条个人复评的来源首评已跳过，暂无合格来源，仍计在剩余中；后续首评或取题时会自动重试补位。`));
  section.append(details);
  return section;
}

function drawProgress(report) {
  const { total, rounds, unassigned } = report;
  const choices = rounds.length || unassigned.done ? [
    { value: "all", label: "全部轮次 · 总览", scope: total, mode: "all" },
  ] : [];
  for (const r of rounds.slice().reverse()) {
    const prefix = rounds.length > 1 ? `${r.round_id} · ` : "";
    choices.push({ value: JSON.stringify([r.round_id, null]), label: `${prefix}本轮总览`, scope: r });
    for (const b of r.batches.slice().reverse()) choices.push({
      value: JSON.stringify([r.round_id, b.version]),
      label: `${prefix}${b.name} · ${fmtTime(b.published_at)}`, scope: r, batch: b,
    });
  }
  if (unassigned.done) choices.push({
    value: "unassigned", label: "历史提交（未关联批次）", scope: unassigned, mode: "unassigned",
  });
  const selected = choices.find((c) => c.value === state.roundSelection) || choices[0];
  const content = selected ? renderProgressScope(selected.scope, selected.batch, selected.mode) : null;
  if (selected?.mode === "all" && unassigned.done) content.append(roundNote(
    `总览已包含 ${unassigned.done} 张未关联批次的历史提交。`));
  const options = choices.map((c) => {
    const option = document.createElement("option");
    option.value = c.value;
    option.textContent = c.label;
    return option;
  });
  const select = $("rounds-select");
  select.replaceChildren(...options);
  select.disabled = !selected;
  state.roundSelection = selected?.value || "";
  select.value = state.roundSelection;
  state.progress = report;
  $("rounds").replaceChildren(...(content ? [content] : []));
  if (!selected) $("rounds").textContent = "还没有发布派票清单。";
}

async function renderRounds() {
  if (state.roundsLoading) return;
  state.roundsLoading = true;
  const box = $("rounds");
  const refresh = $("refresh-rounds");
  const note = $("rounds-note");
  const error = $("rounds-error");
  refresh.disabled = true;
  note.textContent = "正在刷新…";
  error.hidden = true;
  try {
    const report = await api("api/panel/progress");
    // 渲染成功后才换掉旧内容；刷新失败仍可查看所选批次。
    drawProgress(report);
    note.textContent = `已刷新 · ${fmtTime(new Date().toISOString())}（北京时间）`;
  } catch (e) {
    error.textContent = `进度加载失败：${e.message || e.status}。请手动刷新重试。`;
    error.hidden = false;
    note.textContent = box.textContent ? "以下为上次成功读取的数据。" : "";
  } finally {
    state.roundsLoading = false;
    refresh.disabled = false;
  }
}

// -------------------------------------------------------- voter stats

async function renderVoterStats() {
  const table = $("voter-stats");
  if (!table) return;
  const request = ++state.statsRequest;
  const d = state.statsDomain;
  const window = state.statsWindow;
  const query = new URLSearchParams();
  if (d) query.set("domain", d);
  query.set("window", window);
  const refresh = $("refresh-voter-stats");
  const note = $("stats-note");
  const error = $("stats-error");
  $("voter-stats-card").hidden = false;
  $("stats-window").value = window;
  renderStatsDomains();
  table.replaceChildren();
  refresh.disabled = true;
  note.textContent = "正在加载…";
  error.hidden = true;
  let data;
  try {
    data = await readPanel(`api/panel/stats/voters?${query}`);
    if (request !== state.statsRequest) return;
  } catch (e) {
    if (request !== state.statsRequest) return;
    note.textContent = "";
    error.textContent = `评委统计加载失败：${e.message || e.status}。请点击刷新统计重试。`;
    error.hidden = false;
    return;
  } finally {
    if (request === state.statsRequest) refresh.disabled = false;
  }
  note.textContent = `${window === "recent" ? "最近300票" : "全量"}质量指标 · 计数列仍为累计`;
  buildHead(table, [
    { h: "评委", txt: true }, { h: "累计已评" }, { h: "累计跳过" },
    { h: "累计报告题目问题" }, { h: "打平率" }, { h: "埋题一致率" },
    { h: "平均用时" }, { h: "3D 打开率" }, { h: "3D 平均停留" }, { h: "3D 平均拖动" },
    { h: "最近一次" },
  ]);
  if (!data.voters.length) {
    const row = table.insertRow();
    const cell = row.insertCell();
    cell.colSpan = 11;
    cell.className = "sub";
    cell.textContent = "还没有人投票。";
    return;
  }
  for (const v of data.voters) {
    const row = table.insertRow();
    // 表头是右对齐的（th:not(:first-child)），数字要跟着右对齐得靠 td.num，
    // 少了这个 class 表头和数据就各对各的。
    const num = (text) => {
      const cell = row.insertCell();
      cell.className = "num";
      cell.textContent = text;
      return cell;
    };
    row.insertCell().textContent = v.name;
    num(v.judged);
    num(v.skipped);
    num(v.flagged);
    const eq = num("");
    if (v.equal_rate == null) {
      eq.textContent = "—";
      eq.style.opacity = "0.5";
    } else {
      eq.textContent = `${Math.round(v.equal_rate * 100)}%`;
      eq.title = `不相上下 ${v.ties} + 都不行 ${v.both_bad} = ${v.equal}/${v.quality_judged}`;
      // 一半以上的票不给偏好，这个人的票基本不参与排名了，得看一眼
      if (v.equal_rate > 0.5) eq.style.color = "var(--bad, #c0392b)";
    }
    const cons = num("");
    if (v.consistency == null) {
      cons.textContent = "—";
      cons.style.opacity = "0.5";
      cons.title = "当前统计窗口内没有有效埋题复核";
    } else {
      cons.textContent = `${Math.round(v.consistency * 100)}%（${v.repeat_agree}/${v.repeat_scored}）`;
      cons.title = `${v.repeat_agree}/${v.repeat_scored} 次复核一致`;
      // 低于七成通常意味着这个人的票需要人看一眼，别让它混在一列数字里
      if (v.consistency < 0.7) cons.style.color = "var(--bad, #c0392b)";
    }
    num(v.dwell_sec ? `${v.dwell_sec}s` : "—");
    // 3D 三列只算 10-15 记录以后、带 3D 的那些侧；停留和拖动是点开过的
    // 那些侧上的平均，没点开的已经体现在打开率里。
    const open = num(v.m3d_open_rate == null ? "—" : `${Math.round(v.m3d_open_rate * 100)}%`);
    open.title = v.m3d_sides ? `${v.m3d_sides} 侧带 3D 的成品里点开过的比例` : "还没有带 3D 的记录";
    num(v.m3d_avg_sec == null ? "—" : `${v.m3d_avg_sec}s`);
    num(v.m3d_avg_drags == null ? "—" : String(v.m3d_avg_drags));
    num(fmtTime(v.last_at));
  }
}

// ------------------------------------------------------------- feedback

function esc(v) {
  return String(v ?? "").replace(/[&<>"]/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

function renderStatsDomains() {
  // 视频剪辑和装修是两种活：一个人在视频域评了两百对、装修域一对没评，
  // 合起来看是「进度很好」。一致率同理，两个域的题难度不同。
  const wrap = $("stats-domains");
  if (!wrap) return;
  wrap.replaceChildren();
  const mk = (label, key) => {
    const b = document.createElement("button");
    b.className = "ghost";
    b.textContent = label;
    b.setAttribute("aria-current", String(state.statsDomain === key));
    b.addEventListener("click", () => {
      state.statsDomain = key;
      renderVoterStats();
    });
    wrap.append(b);
  };
  mk("全部领域", "");
  for (const x of state.overview?.domains || []) mk(x.label || x.key, x.key);
}

async function renderFeedback() {
  const card = $("feedback-card");
  let data;
  try {
    data = await api("api/panel/feedback");
  } catch (e) {
    card.hidden = true;
    return;
  }
  card.hidden = false;
  const list = $("feedback-list");
  list.innerHTML = "";
  if (!data.items.length) {
    list.innerHTML = '<p class="sub">还没有评委留下理由。</p>';
    return;
  }
  for (const it of data.items) {
    const row = document.createElement("div");
    row.className = "fb" + (it.flagged ? " fb-flagged" : "");
    // 谁赢了写名字，不写「左/右」：choice 存的是规范序，不是评委看到的位置。
    let verdict, vclass = "fb-verdict";
    if (it.winner) verdict = `${it.winner} 胜`;
    else if (it.choice === "tie") { verdict = "不相上下"; vclass += " fb-equal"; }
    else if (it.choice === "both_bad") { verdict = "都不行"; vclass += " fb-equal"; }
    else if (it.choice === "skipped") { verdict = "跳过"; vclass += " fb-equal"; }
    else verdict = it.choice;
    const tags =
      (it.flagged ? '<span class="fb-tag fb-bad">题目有问题</span>' : "") +
      (it.is_repeat ? '<span class="fb-tag">埋题复核</span>' : "");
    row.innerHTML =
      `<div class="fb-head">` +
        `<span class="fb-seq">#${it.seq ?? "?"}</span>` +
        `<span class="fb-pair">${esc(it.contestant_a)}` +
        `<i>vs</i>${esc(it.contestant_b)}</span>` +
        `<span class="${vclass}">${esc(verdict)}</span>${tags}` +
      `</div>` +
      `<div class="fb-meta">${esc(it.voter || "?")}` +
        ` · ${fmtTime(it.voted_at, { withYear: false })}` +
        (it.dwell_sec ? ` · 看了 ${it.dwell_sec}s` : "") +
        (it.left ? ` · 左边 ${esc(it.left)}` : "") +
      `</div>`;
    const body = document.createElement("div");
    body.className = "fb-comment";
    body.textContent = it.comment || "（无）";
    row.append(body);
    list.append(row);
  }
}


async function skipPair() {
  if (!state.pair || state.pairLoading || state.voted) return;
  state.voted = true;
  updateVoteGate();
  try {
    await api("api/panel/skip", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        assignment_id: state.pair.assignment_id,
        comment: $("vote-comment").value,
        dwell_ms: state.shownAt ? Date.now() - state.shownAt : 0,
        m3d: m3dUsage(),
      }),
    });
  } catch (e) {
    state.voted = false;
    updateVoteGate();
    $("vote-prompt").textContent = `跳过失败：${e.message}`;
    return;
  }
  state.lastSubmission = "上一对已记为「题目有问题」并跳过。";
  $("vote-prompt").textContent = "已记为「题目有问题」，跳过这一对。";
  $("vote-comment").disabled = true;
  $("btn-skip").hidden = true;
  await loadPair();
}


// ------------------------------------------------------- browse (admin)
//
// 只读地翻结果：不发对子、不记票、不动 next_pair 的队列，模型名直接写在
// 标题上。评题页刻意是盲的、一次一对、投过才翻页，那是为了票可信；确认
// 「这批到底跑出了什么」时那套流程是反的——管理员得投几十票才看得全，投出
// 来的票还污染统计。

async function loadBrowse() {
  const domain = state.browse?.domain || "";
  const data = await api(
    `api/panel/admin/browse${domain ? `?domain=${encodeURIComponent(domain)}` : ""}`);
  const keep = state.browse?.tasks?.[state.browse?.index]?.task_id;
  const index = Math.max(0, data.tasks.findIndex((t) => t.task_id === keep));
  state.browse = {
    tasks: data.tasks, domain, index,
    left: state.browse?.left ?? null, right: state.browse?.right ?? null,
  };
  renderBrowseDomains();
  renderBrowseTasks();
  showBrowseTask(index);
}

function renderBrowseDomains() {
  const wrap = $("browse-domains");
  wrap.replaceChildren();
  const mk = (label, key) => {
    const b = document.createElement("button");
    b.className = "ghost";
    b.textContent = label;
    b.setAttribute("aria-current", String((state.browse?.domain || "") === key));
    b.addEventListener("click", () => {
      state.browse.domain = key;
      state.browse.index = 0;
      loadBrowse();
    });
    wrap.append(b);
  };
  mk("全部领域", "");
  for (const d of state.overview?.domains || []) mk(d.label || d.key, d.key);
}

function renderBrowseTasks() {
  const sel = $("browse-task");
  sel.replaceChildren();
  state.browse.tasks.forEach((t, i) => {
    const o = document.createElement("option");
    o.value = String(i);
    const head = (t.brief || "").replace(/\s+/g, " ").slice(0, 42);
    o.textContent = `#${t.seq} ${head}… （${t.delivered}/${t.runs.length} 有成品）`;
    sel.append(o);
  });
  sel.onchange = () => showBrowseTask(Number(sel.value));
  $("browse-prev").onclick = () => showBrowseTask(state.browse.index - 1);
  $("browse-next").onclick = () => showBrowseTask(state.browse.index + 1);
}

// 素材清单翻到这道题才取：一次列全部题的素材目录，共享盘上要几十秒。
function showBrowseAssets(task) {
  if (task.input_assets) {
    renderInputAssets(task, "browse-assets");
    return;
  }
  const host = $("browse-assets");
  const current = () => state.browse?.tasks?.[state.browse.index] === task;
  host.hidden = false;
  host.textContent = "正在加载题目素材…";
  api(`api/panel/tasks/${task.task_id}/input`).then((data) => {
    task.input_assets = data.input_assets;
    if (current()) renderInputAssets(task, "browse-assets");
  }).catch((e) => {
    if (current()) host.textContent = `题目素材加载失败：${e.message || e.status}`;
  });
}

function showBrowseTask(index) {
  const tasks = state.browse.tasks;
  if (!tasks.length) {
    $("browse-note").textContent = "这个领域下还没有题。";
    return;
  }
  const i = Math.min(Math.max(index, 0), tasks.length - 1);
  state.browse.index = i;
  const task = tasks[i];
  $("browse-task").value = String(i);
  $("browse-prev").disabled = i === 0;
  $("browse-next").disabled = i === tasks.length - 1;
  $("browse-seq").textContent = `#${task.seq}`;
  $("browse-brief").textContent = task.brief || "";
  showBrowseAssets(task);
  $("browse-note").textContent =
    `第 ${i + 1} / ${tasks.length} 题 · ${task.runs.length} 个选手，`
    + `${task.delivered} 个交了成品`;
  // 两侧选过的选手翻题后沿用：这道题有同一个「模型 · harness」就摆它。
  // 没选过或这道题没有它，默认摆前两个有成品的选手；没有就退回前两个，让「未交付」也看得见。
  const withArt = task.runs.filter((r) => r.has_artifact);
  const pick = withArt.length >= 2 ? withArt : task.runs;
  const kept = (side) => task.runs.find((r) => browseKey(r) === state.browse[side])?.run_id;
  fillBrowsePicker("left", task, kept("left") || pick[0]?.run_id);
  fillBrowsePicker("right", task, kept("right") || pick[1]?.run_id || pick[0]?.run_id);
}

function browseKey(run) {
  return `${run.model}|${run.harness}`;
}

function fillBrowsePicker(side, task, runId) {
  const sel = $(`browse-pick-${side}`);
  sel.replaceChildren();
  for (const r of task.runs) {
    const o = document.createElement("option");
    o.value = r.run_id;
    const mark = r.status === "done" ? "✓" : r.has_model3d ? "△" : "✗";
    o.textContent = `${mark} ${short(r.model)} · ${r.harness}`;
    sel.append(o);
  }
  sel.value = runId || task.runs[0]?.run_id || "";
  sel.onchange = () => {
    state.browse[side] = browseKey(task.runs.find((r) => r.run_id === sel.value));
    showBrowseRun(side, task, sel.value);
  };
  showBrowseRun(side, task, sel.value);
}

function short(model) {
  return shortModel(model);
}

function showBrowseRun(side, task, runId) {
  const run = task.runs.find((r) => r.run_id === runId);
  const host = $(`bviewer-${side}`);
  host.replaceChildren();
  const selectedRuns = ["left", "right"].map((s) =>
    task.runs.find((r) => r.run_id === $(`browse-pick-${s}`).value));
  renderPhotoGalleryHint(task, selectedRuns, "browse-photo-hint");
  if (!run) {
    $(`bwho-${side}`).textContent = "";
    $(`bstate-${side}`).textContent = "—";
    $(`bstats-${side}`).textContent = "";
    return;
  }
  $(`bwho-${side}`).textContent = `${short(run.model)} · ${run.harness}`;
  const bits = [];
  if (run.outcome) bits.push(run.outcome);
  if (run.detail) bits.push(String(run.detail).slice(0, 80));
  if (run.has_model3d) bits.push("有 3D 文件");
  if (run.extra_artifacts) bits.push(`另有 ${run.extra_artifacts} 张图`);
  $(`bstats-${side}`).textContent = bits.join(" · ");
  const shown = mountSide(side, run, task.domain, { prefix: "b", gate: false });
  // 和评题页一样：效果图出来后，后台先下摆着的两个选手的 3D 模型，点开
  // 「3D 空间」就快。队列只留眼下摆着的这两个，翻走了的不再下。
  mediaReady(shown).then(() => {
    if (state.browse?.tasks?.[state.browse.index] !== task) return;
    const ids = ["left", "right"].map((s) => $(`browse-pick-${s}`).value);
    prefetch.queue = task.runs
      .filter((r) => ids.includes(r.run_id) && r.has_artifact && r.has_model3d)
      .map((r) => `api/panel/runs/${r.run_id}/model3d`);
    pumpPrefetch();
  });
}
