"""Host-owned capability/slot checks and deterministic rendering of trusted data."""
from guide import normalize_item_name


def need(tool, edition, detail):
    return {"tool": tool, "edition": edition, "detail": detail}


def slot(kind, *, ids=(), answer="", needs=(), status="", reason="", required=()):
    return {"kind": kind, "ids": list(dict.fromkeys(ids)), "answer": answer, "needs": list(needs),
            "status": status, "reason": reason, "required": list(dict.fromkeys(required))}


def matching_item(product, item):
    wanted = normalize_item_name(product)
    return bool(wanted) and wanted in {normalize_item_name(v)
                                      for v in (item["id"], item["name"], *item.get("aliases", []))}


def shop_lookup(task, sources):
    """Accept a verified exact match or a status for the same requested entity."""
    product = task["product"]
    if not product:
        return None, None
    for source in sources:
        if source.get("工具") != "find_shop_item" or source.get("檔期") not in task["editions"]:
            continue
        raw = source.get("商城", {})
        if raw.get("status") == "found" and len(raw.get("items", [])) == 1:
            item = raw["items"][0]
            if matching_item(product, item):
                return source, item
        requested = source.get("查詢參數", {}).get("name", "")
        if normalize_item_name(product) == normalize_item_name(requested):
            return source, None
    return None, None


def scoped_evidence(task, sources, evidence):
    """Scope by trusted source metadata, not by model-supplied ID or prose."""
    allowed, computations = set(), []
    for source in sources:
        name = source.get("工具")
        if name == "calculate":
            computations.extend(source.get("段落", []))
            continue
        if source.get("檔期") not in task["editions"]:
            continue
        if name == "get_my_event_progress" and task["account"] != "self":
            continue
        allowed.update(r["段落ID"] for r in source.get("段落", []) if r["段落ID"] in evidence)
    # Calculation dependencies must themselves be in scope; support chained computations.
    for _ in range(len(computations)):
        for row in computations:
            dependencies = row.get("運算依據", [])
            if dependencies and set(dependencies) <= allowed and row["段落ID"] in evidence:
                allowed.add(row["段落ID"])
    return {key: row for key, row in evidence.items() if key in allowed}


def progress_source(task, sources):
    return next((s for s in sources if s.get("工具") == "get_my_event_progress"
                 and s.get("檔期") in task["editions"] and task["account"] == "self"), None)


def source_ids(source, evidence):
    return [r["段落ID"] for r in source.get("段落", []) if r["段落ID"] in evidence]


def inspect_slots(task, sources, evidence):
    """從本輪同檔期的來源核對商品、商城清單及本人餘額。"""
    kind, editions = task["kind"], task["editions"]
    scoped = scoped_evidence(task, sources, evidence)
    edition = editions[0] if editions else ""
    product_source, item = shop_lookup(task, sources)
    if kind in {"item_price", "redemption_gap"}:
        if product_source is None:
            return slot("missing", needs=[need("find_shop_item", edition, f"核對指定商品 {task['product']}")])
        status = product_source.get("狀態")
        ids = source_ids(product_source, scoped)
        if status == "not_found" and ids:
            # Never use a generic rule or another product to explain a failed transaction.
            return slot("direct", ids=ids, answer="\n".join(scoped[i]["原文"] for i in ids))
        if status in ("ambiguous", "need_name"):
            return slot("blocked", status="clarify", reason="商品尚未唯一確認。")
        if status != "found" or item is None:
            return slot("blocked", status="unavailable", reason="無法確認指定商品。")
        item_key = f"{product_source['檔期']}/shop-items/{item['id']}"
        if item_key not in scoped:
            return slot("blocked", status="unavailable", reason="缺少已核對商品證據。")
        if kind == "item_price":
            text = f"「{item['name']}」需要 {item['price']} 枚星星幣。"
            return slot("direct", ids=[item_key], answer=text)
    if kind == "catalog":
        source = next((s for s in sources if s.get("工具") == "list_shop_items"
                       and s.get("檔期") == edition), None)
        if source is None:
            return slot("missing", needs=[need("list_shop_items", edition, "取得完整商城清單")])
        listing = source.get("商城", {})
        if listing.get("status") != "listed":
            return slot("blocked", status="unavailable", reason="完整商城清單未取得。")
        ids = source_ids(source, scoped)
        items = listing["items"]
        keys = [f"{edition}/shop-items/{i['id']}" for i in items]
        if not ids or not set(keys) <= set(ids):
            return slot("blocked", status="unavailable", reason="商城清單證據不完整。")
        text = f"{listing['title']}商城共 {len(items)} 件商品。"
        if items:
            lines = []
            for i in items:
                line = f"- {i['name']}：{i['price']} 枚星星幣"
                lines.append(line)
            text += "\n\n" + "\n".join(lines)
        return slot("direct", ids=ids, answer=text)

    if kind not in {"balance", "redemption_gap"}:
        raise ValueError(f"未知的業務查詢類型：{kind}")
    progress = progress_source(task, sources)
    if progress is None:
        return slot("missing", needs=[need("get_my_event_progress", edition, "取得本人活動紀錄")])
    raw = progress.get("本人紀錄", {})
    if progress.get("狀態") != "found" or raw.get("檔期") != edition:
        return slot("blocked", status="unavailable", reason="該期本人紀錄未取得。")
    ids = source_ids(progress, scoped)
    if not ids:
        return slot("blocked", status="unavailable", reason="缺少本人紀錄來源。")
    dated = raw.get("紀錄日期", "")
    coins = raw.get("星星幣")
    if type(coins) is not int or coins < 0:
        return slot("blocked", status="no_evidence", reason="紀錄未提供有效餘額。")
    if kind == "redemption_gap":
        gap = max(0, item["price"] - coins)
        text = (f"本人於 {edition} 的紀錄餘額為 {coins} 枚星星幣；"
                f"「{item['name']}」價格為 {item['price']} 枚，")
        text += (f"距離價格門檻還差 {gap} 枚。" if gap else "已達價格門檻。")
        text += "這只代表價格門檻，不代表已符合所有兌換資格。"
        return slot("direct", ids=[item_key, *ids], answer=text)
    return slot("direct", ids=ids, answer=f"本人於 {edition} 的紀錄餘額為 {coins} 枚星星幣（紀錄日期：{dated}）。")
