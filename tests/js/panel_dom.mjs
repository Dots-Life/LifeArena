// Minimal DOM shared by the panel's synthetic module tests.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

class Node {
  constructor(tag, allowHTML = false) {
    this.allowHTML = allowHTML;
    this.tagName = tag.toUpperCase();
    this.children = []; this.listeners = {}; this.dataset = {}; this.style = {};
    this.attributes = {}; this.className = ""; this.hidden = false;
    this.disabled = false; this._text = "";
  }
  set textContent(value) { this._text = String(value); this.children = []; }
  get textContent() { return this._text + this.children.map((n) => n.textContent).join(""); }
  set innerHTML(value) {
    assert.ok(this.allowHTML, `API content must be rendered as text, not HTML: ${value}`);
    this.textContent = value;
  }
  focus() { document.activeElement = this; }
  pause() { this.paused = true; }
  append(...nodes) {
    for (const node of nodes) { node.parentElement = this; this.children.push(node); }
  }
  replaceChildren(...nodes) { this._text = ""; this.children = []; this.append(...nodes); }
  insertRow() { const row = new Node("tr"); this.append(row); return row; }
  insertCell() { const cell = new Node("td"); this.append(cell); return cell; }
  get rows() { return this.children.filter((n) => n.tagName === "TR"); }
  get cells() { return this.children.filter((n) => ["TD", "TH"].includes(n.tagName)); }
  get lastElementChild() { return this.children.at(-1); }
  setAttribute(key, value) { this.attributes[key] = String(value); }
  getAttribute(key) { return this.attributes[key]; }
  addEventListener(type, handler) { (this.listeners[type] ||= []).push(handler); }
  dispatch(type, event = {}) {
    event.target ||= this;
    for (const handler of this.listeners[type] || []) handler(event);
    if (type === "click") this.parentElement?.dispatch(type, event);
  }
  dispatchEvent(event) { this.dispatch(event.type); }
  click() { if (!this.disabled) this.dispatch("click"); }
  find(predicate) {
    return [...(predicate(this) ? [this] : []), ...this.children.flatMap((n) => n.find(predicate))];
  }
}

export async function createPanelDOM({ allowHTML = false } = {}) {
  const html = await readFile(new URL("../../src/life_arena/webapp/static/panel.html", import.meta.url), "utf8");
  const fromTag = (tag, source) => {
    const node = new Node(tag, allowHTML);
    node.hidden = /\shidden(?:\s|>)/.test(source);
    node.disabled = /\sdisabled(?:\s|>)/.test(source);
    node.className = source.match(/\bclass="([^"]+)"/)?.[1] || "";
    return node;
  };
  const elements = new Map([...html.matchAll(/<([\w-]+)[^>]*\bid="([^"]+)"[^>]*>/g)].map((m) => {
    const node = fromTag(m[1], m[0]); node.id = m[2]; return [node.id, node];
  }));
  const tabs = [...html.matchAll(/<button\b[^>]*data-tab="([^"]+)"[^>]*>/g)].map((m) => {
    const node = elements.get(m[0].match(/\bid="([^"]+)"/)?.[1]) || fromTag("button", m[0]);
    node.dataset.tab = m[1]; return node;
  });
  const votes = [...html.matchAll(/<button\b[^>]*data-choice="([^"]+)"[^>]*>/g)].map((m) => {
    const node = fromTag("button", m[0]); node.dataset.choice = m[1]; return node;
  });
  const placeholders = new Map([".stage", ".votebar", ".brief-strip"].map((key) => {
    const source = html.match(new RegExp(`<div class="${key.slice(1)}"[^>]*>`))[0];
    return [key, fromTag("div", source)];
  }));
  globalThis.document = Object.assign(new Node("document"), {
    visibilityState: "visible",
    createElement: (tag) => new Node(tag, allowHTML),
    getElementById: (id) => elements.get(id),
    querySelector: (selector) => placeholders.get(selector),
    querySelectorAll: (selector) => {
      if (selector === ".panel-tabs button") return tabs;
      if (selector === ".votes button[data-choice]") return votes;
      if (selector === ".panel-view") return [...elements.values()].filter((n) => n.className === "panel-view");
      if (selector === "#pv-judge video, #pv-judge audio") {
        return ["viewer-left", "viewer-right", "judge-assets"].flatMap((id) =>
          elements.get(id).find((n) => ["VIDEO", "AUDIO"].includes(n.tagName)));
      }
      return [];
    },
  });
  return { elements, tabs, votes, placeholders };
}
