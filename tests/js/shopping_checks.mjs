import assert from "node:assert/strict";
import test from "node:test";
import { createPanelDOM } from "./panel_dom.mjs";
import { mountShoppingChecks } from "../../src/life_arena/webapp/static/shopping_checks.js";

test("shopping notes use the supplied checklist and original item IDs without reading the brief", async () => {
  const { elements, placeholders } = await createPanelDOM();
  const root = elements.get("pv-judge");
  root.classList = { add() {} };
  root.querySelector = (selector) => placeholders.get(selector) || document.createElement("span");
  placeholders.get(".stage").after = (node) => root.append(node);
  const pair = { assignment_id: "pair", left: { run_id: "left" }, right: { run_id: "right" } };
  let saved, reason;
  const checks = mountShoppingChecks({
    pair,
    api: async (_, options) => {
      if (options) saved = JSON.parse(options.body).marks;
      return { marks: {} };
    },
    onReason: (text) => { reason = text; },
  });
  await checks.flush();
  const items = [
    { id: "one", quote: "“first”" },
    { id: "two", quote: "first" },
    { id: "three", quote: "second" },
    { id: "skip", quote: "evidence", kind: "evidence_integrity" },
  ];
  for (const side of ["left", "right"]) {
    root.dispatch("shopping-checks-ready", {
      target: { closest: (selector) => selector === "#viewer-" + side },
      detail: { src: "artifacts/" + side, checklist: { items } },
    });
  }
  const [body] = root.find((n) => n.tagName === "TBODY");
  assert.deepEqual(body.rows.map((row) => row.cells[0].textContent), ["first", "second"]);
  body.rows[0].cells[1].find((n) => n.dataset.value === "fail")[0].onclick();
  body.rows[1].cells[2].find((n) => n.dataset.value === "unknown")[0].onclick();
  await checks.flush();
  assert.deepEqual(saved, {left: {"one+two": "fail"}, right: {three: "unknown"}});
  root.find((n) => n.className === "check-reason")[0].onclick();
  assert.equal(reason, "A：first（不满足）；B：second（待核实）");
});
