# 电商赛道模板

用户提出购物需求（预算、尺寸、使用场景、已有设备等约束），模型用只读的商品工具查证，把中文购买建议写到 `/output/answer.md`。不下单、不联系商家。答案没有自动评分，由人评。

| 文件 | 作用 |
|---|---|
| 题库 YAML | 由使用者自带，构建时用 `--source` 传入；本仓库不发布题目 |
| [`harness_prompt.j2`](harness_prompt.j2) | 题面之后附的说明：用工具核实、引用商品短 ID、查不到就说不确定、只查询不购买、答案存到 `/output/answer.md` |
| [`tools.json`](tools.json) | 三个购物工具的名称、说明和参数格式，与首期评测时 MCP 服务返回给模型的完全一致 |
| [`task.toml`](task.toml)、[`tests/`](tests/) | 题包配置；验证器不打分，只建空的 `reward.json` |

## 评测设置

Dots 运营[购物工具服务](../../../docs/architecture.md#what-models-can-use)。仓库公开工具接口和调用方式，服务及商品数据由平台提供。

## 购物工具

三个工具都是只读的，走 MCP（streamable HTTP），服务名 `shopping`：

| 工具 | 作用 | 参数 |
|---|---|---|
| `search_ecom` | 在电商平台搜商品，可一次传多个查询词，每词最多 20 件候选；只返回文字摘要（商品短 ID、名称、规格、价格、到手价） | `query`（字符串数组）、`sortBy`（`PRICE_ASC` / `PRICE_DESC` / `SALES_QTY`）、`userId`（可为 null） |
| `fetch_product` | 按商品短 ID 取详情：规格、图片、评价、卖家信息；一次最多 12 件 | `product_ids`（如 `["product-x1c"]`） |
| `search_smzdm` | 在比价平台查跨平台（天猫、京东、拼多多等）的当前价、历史价和促销 | `product_query`，可选 `mall_name`、`brand_name`、`min_price`、`max_price` |

完整说明和 JSON Schema 见 [`tools.json`](tools.json)。返回给模型的是图文混排内容：

- 商品用短 ID 指代，如 `product-x1c`，模型拿它再调 `fetch_product`。
- `fetch_product` 每件商品最多 6 张图，整次最多 12 张，图片压成低分辨率 JPEG；评价图不给。文字超长时提示模型分批查询。
- 出错时返回 `isError: true` 和 `{"ok": false, "error": "..."}`。
