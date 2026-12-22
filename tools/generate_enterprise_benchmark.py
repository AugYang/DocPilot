"""Generate deterministic synthetic Enterprise Benchmark V2 artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.config_data import PROJECT_ROOT, settings

CORPUS_DIR = PROJECT_ROOT / "evaluation/corpus/enterprise_v2"
DATASET_PATH = PROJECT_ROOT / "evaluation/datasets/enterprise_v2.json"

# filename, category, title, primary fact, secondary fact, q1, q2, type1, type2
DOCS = [
    ("01_aurora_x1.txt", "product_sku", "Aurora X1 手机",
     "SKU AX1-128-BLK 对应曜石黑 128GB 版本，模拟售价 3299 元。",
     "Aurora X1 支持 45W 有线快充，但不支持无线充电。",
     "SKU AX1-128-BLK 对应什么商品和容量？", "Aurora X1 的有线充电功率是多少？",
     "exact_match", "numeric_query"),
    ("02_aurora_x1_pro.txt", "product_sku", "Aurora X1 Pro 手机",
     "SKU AX1P-256-BLK 对应曜石黑 256GB Pro 版本，模拟售价 4299 元。",
     "Aurora X1 Pro 支持 65W 有线快充和 15W 无线充电。",
     "AX1P-256-BLK 是普通版还是 Pro 版？", "Aurora X1 Pro 支持多少瓦无线充电？",
     "hard_negative", "numeric_query"),
    ("03_novabook_n14.txt", "product_sku", "NovaBook N14 笔记本",
     "型号 NB-N14-I5-16 配备 i5 处理器、16GB 内存和 512GB 固态硬盘。",
     "NovaBook N14 标准版重量为 1.45 千克，接口包含两个 USB-A。",
     "NB-N14-I5-16 的内存和硬盘配置是什么？", "NovaBook N14 标准版有几个 USB-A 接口？",
     "exact_match", "numeric_query"),
    ("04_novabook_n14_air.txt", "product_sku", "NovaBook N14 Air 笔记本",
     "型号 NB-N14A-I5-16 配备 i5 处理器、16GB 内存和 1TB 固态硬盘。",
     "NovaBook N14 Air 重量为 1.18 千克，仅提供一个 USB-A 接口。",
     "哪一个型号是配备 1TB 硬盘的 N14 Air？", "N14 Air 和标准版的重量是否相同？",
     "hard_negative", "semantic_paraphrase"),
    ("05_sonicpods_s2.txt", "product_sku", "SonicPods S2 耳机",
     "SKU SP-S2-WHT 是白色标准版，单次续航 6 小时。",
     "SonicPods S2 充电盒提供额外 18 小时续航，不支持主动降噪。",
     "SP-S2-WHT 的单次续航多久？", "SonicPods S2 有没有主动降噪？",
     "exact_match", "semantic_paraphrase"),
    ("06_sonicpods_s2_pro.txt", "product_sku", "SonicPods S2 Pro 耳机",
     "SKU SP-S2P-WHT 是白色 Pro 版，单次续航 8 小时。",
     "SonicPods S2 Pro 支持主动降噪，充电盒提供额外 24 小时续航。",
     "SP-S2P-WHT 与 SP-S2-WHT 是同一版本吗？", "Pro 版耳机的充电盒能增加多少小时续航？",
     "hard_negative", "numeric_query"),
    ("07_airpure_ap300.txt", "product_sku", "AirPure AP-300 空气净化器",
     "型号 AP-300 适用面积为 35 至 50 平方米，颗粒物 CADR 为 420m³/h。",
     "AP-300 使用 AP-300-FLT 复合滤芯，建议每 12 个月检查一次。",
     "AP-300 适合多大面积的房间？", "AP-300 应使用哪个滤芯型号？",
     "numeric_query", "exact_match"),
    ("08_airpure_filter.txt", "inventory", "AirPure 替换滤芯",
     "SKU AP-300-FLT 是 AP-300 专用复合滤芯，不适用于 AP-500。",
     "滤芯未拆封时保质期为 24 个月，库存低于 20 件时触发补货提醒。",
     "AP-300-FLT 能否安装到 AP-500？", "AP-300-FLT 库存低于多少件会提醒补货？",
     "hard_negative", "numeric_query"),
    ("09_mixpro_mx700.txt", "product_sku", "MixPro MX-700 料理机",
     "型号 MX-700 额定功率 1200W，标准杯容量 1.8 升。",
     "MX-700 连续运行不得超过 3 分钟，冷却 10 分钟后方可再次启动。",
     "MX-700 的功率和杯体容量是多少？", "料理机连续运行三分钟后需要冷却多久？",
     "numeric_query", "long_document"),
    ("10_brewmaster_c20.txt", "product_sku", "BrewMaster C20 咖啡机",
     "SKU BM-C20-SLV 为银色版本，水箱容量 1.5 升。",
     "BrewMaster C20 兼容直径 54 毫米粉碗，不兼容胶囊咖啡。",
     "BM-C20-SLV 的水箱容量是多少？", "C20 能否使用胶囊咖啡？",
     "exact_match", "semantic_paraphrase"),
]

DOCS += [
    ("11_order_cutoff.txt", "order_processing", "订单截单规则",
     "工作日 16:00 前支付成功的现货订单通常当日进入仓库处理。",
     "16:00 后支付的订单顺延至下一个工作日，周末订单统一周一处理。",
     "工作日下午四点前付款的现货订单何时处理？", "周六支付的普通现货订单什么时候处理？",
     "semantic_paraphrase", "numeric_query"),
    ("12_order_cancellation.txt", "order_processing", "订单取消规则",
     "状态为待处理的订单可由用户自助取消，订单号示例 ORD-2026-1048。",
     "进入拣货中的订单不能自助取消，需由客服提交仓库拦截申请。",
     "ORD-2026-1048 在待处理状态能否自助取消？", "订单已经开始拣货后应如何取消？",
     "exact_match", "customer_sop"),
    ("13_preorder.txt", "order_processing", "预售订单规则",
     "预售商品 PS-AURORA-01 的预计发货日为 2026 年 12 月 15 日。",
     "预售订单与现货订单合并结算时，整单默认等待预售商品到货后发出。",
     "PS-AURORA-01 预计哪天发货？", "预售和现货一起结算会分开发货吗？",
     "exact_match", "semantic_paraphrase"),
    ("14_invoice.txt", "order_processing", "电子发票规则",
     "电子普通发票可在订单完成后 30 天内申请。",
     "企业增值税专用发票需提交企业名称、税号、地址电话和开户行信息。",
     "订单完成后多久还能申请电子普通发票？", "申请企业专票需要哪些企业资料？",
     "numeric_query", "semantic_paraphrase"),
    ("15_standard_shipping.txt", "shipping", "标准配送政策",
     "标准配送覆盖主要城市，预计 3 至 5 个工作日送达。",
     "偏远地区订单加收 18 元服务费，预计时效增加 2 个工作日。",
     "标准配送通常需要几个工作日？", "偏远地区标准配送要增加多少费用和时间？",
     "numeric_query", "long_document"),
    ("16_express_shipping.txt", "shipping", "加急配送政策",
     "加急配送仅覆盖指定城区，预计 1 至 2 个工作日送达。",
     "加急服务费为 35 元，单笔订单超过 20 千克时不可使用。",
     "加急配送最快多久送达？", "超过多少千克不能选择加急服务？",
     "numeric_query", "hard_negative"),
    ("17_cold_chain.txt", "shipping", "冷链配送政策",
     "冷链商品使用温控箱配送，签收后应在 30 分钟内放入冷藏或冷冻环境。",
     "冷链订单不支持放置驿站，也不能与普通商品合并配送。",
     "冷链商品签收后多久内要放入低温环境？", "冷链订单可以送到驿站吗？",
     "numeric_query", "semantic_paraphrase"),
    ("18_international_shipping.txt", "shipping", "跨境配送政策",
     "模拟跨境配送支持新加坡和新西兰，预计 7 至 12 个工作日。",
     "收件人需自行承担目的地关税，含电池商品暂不支持跨境配送。",
     "跨境配送到新西兰预计多久？", "含电池商品能否使用跨境配送？",
     "numeric_query", "hard_negative"),
    ("19_general_returns.txt", "returns", "普通商品退货规则",
     "未使用且包装完整的普通商品可在签收后 7 天内申请退货。",
     "非质量问题退货由用户承担寄回运费，退款不包含原加急服务费。",
     "普通商品签收后几天内可退货？", "非质量问题退货的寄回运费由谁承担？",
     "numeric_query", "semantic_paraphrase"),
    ("20_electronics_returns.txt", "returns", "电子产品退货规则",
     "已激活的手机和电脑仅在质量故障时支持 7 天退货。",
     "未激活且序列号一致的电子产品可按普通商品流程申请退货。",
     "已经激活的手机可以无理由退货吗？", "未激活电子产品退货时要核对什么标识？",
     "hard_negative", "exact_match"),
]

DOCS += [
    ("21_beauty_returns.txt", "returns", "美妆商品退货规则",
     "已拆封的口红、面霜等美妆商品因卫生原因不支持无理由退货。",
     "运输破损或商品质量问题须在签收后 48 小时内提交照片凭证。",
     "拆封后的口红能否无理由退货？", "美妆商品运输破损要在多久内提交凭证？",
     "hard_negative", "numeric_query"),
    ("22_repair_service.txt", "after_sales", "维修服务流程",
     "用户提交维修申请后会获得维修单号，例如 RMA-260045。",
     "服务中心收件后 2 个工作日内完成检测，并在报价确认后开始维修。",
     "RMA-260045 是什么类型的编号？", "服务中心收到设备后多久完成检测？",
     "exact_match", "numeric_query"),
    ("23_warranty.txt", "after_sales", "产品保修政策",
     "手机和笔记本整机享有 24 个月有限保修，保修期从首次购买日计算。",
     "进液、摔落和未经授权的拆修属于人为损坏，不在有限保修范围内。",
     "手机整机的有限保修期是多久？", "设备进液是否属于有限保修？",
     "numeric_query", "long_document"),
    ("24_silver_membership.txt", "membership", "银卡会员权益",
     "银卡会员每消费 1 元累计 1 积分，生日月获得 1.5 倍积分。",
     "银卡会员每自然月可领取一张满 200 减 10 元运费券。",
     "银卡会员平时每消费一元积几分？", "银卡生日月的积分倍率是多少？",
     "numeric_query", "hard_negative"),
    ("25_gold_membership.txt", "membership", "金卡会员权益",
     "金卡会员每消费 1 元累计 2 积分，生日月获得 3 倍积分。",
     "金卡会员享受标准配送免运费，但加急与冷链附加费不减免。",
     "金卡会员每消费一元积几分？", "金卡免运费是否包含加急附加费？",
     "hard_negative", "semantic_paraphrase"),
    ("26_new_user_coupon.txt", "promotion", "新用户优惠券",
     "新用户券 NEW30 满 199 元减 30 元，领取后 14 天内有效。",
     "NEW30 不可与会员等级折扣叠加，每个账号仅可使用一次。",
     "NEW30 的使用门槛和优惠金额是多少？", "NEW30 领取后有效期多久？",
     "exact_match", "numeric_query"),
    ("27_category_coupon.txt", "promotion", "品类优惠券",
     "家电券 HOME80 满 1000 元减 80 元，仅适用于家电分类。",
     "HOME80 可与免运费权益同时使用，但不能与其他满减券叠加。",
     "HOME80 能用于哪类商品？", "HOME80 可以和免运费权益一起用吗？",
     "exact_match", "semantic_paraphrase"),
    ("28_payment_refund.txt", "payment", "支付与退款时效",
     "银行卡退款在平台审核后预计 3 至 7 个工作日原路到账。",
     "数字钱包退款预计 1 至 3 个工作日到账，具体时间以支付机构为准。",
     "银行卡退款审核后多久原路到账？", "数字钱包退款通常比银行卡退款快吗？",
     "numeric_query", "semantic_paraphrase"),
    ("29_inventory_reservation.txt", "inventory", "库存预留规则",
     "下单未支付时库存预留 20 分钟，超时后系统自动释放。",
     "银行转账订单不实时预留库存，到账后按当时可用库存确认。",
     "未支付订单会预留库存多久？", "银行转账订单是否在下单时锁定库存？",
     "numeric_query", "long_document"),
    ("30_customer_sop.txt", "customer_service", "客服升级处理规范",
     "一般咨询首次响应目标为 5 分钟，工单编号示例 CS-260117。",
     "涉及人身安全或大额重复扣款的事件标记为 P1，并立即升级值班主管。",
     "一般在线咨询的首次响应目标是多久？", "哪些事件需要标记 P1 并立即升级？",
     "numeric_query", "customer_sop"),
]

LONG_DOCS = {"09_mixpro_mx700.txt", "15_standard_shipping.txt", "23_warranty.txt",
             "29_inventory_reservation.txt", "30_customer_sop.txt"}

# Second question of the left document requires both documents, yielding eight
# deliberately labelled multi-document questions without changing the facts.
MULTI = {
    "01_aurora_x1.txt": "02_aurora_x1_pro.txt",
    "03_novabook_n14.txt": "04_novabook_n14_air.txt",
    "05_sonicpods_s2.txt": "06_sonicpods_s2_pro.txt",
    "07_airpure_ap300.txt": "08_airpure_filter.txt",
    "11_order_cutoff.txt": "13_preorder.txt",
    "15_standard_shipping.txt": "16_express_shipping.txt",
    "19_general_returns.txt": "20_electronics_returns.txt",
    "24_silver_membership.txt": "25_gold_membership.txt",
}


def _document_text(title: str, primary: str, secondary: str, *, long: bool) -> str:
    sections = [
        "【Synthetic Benchmark / 非真实业务数据】",
        f"# {title}",
        "本文档仅用于 DocPilot Enterprise Benchmark V2 检索实验。",
        "## 核心规则", primary,
        "## 操作说明",
        "客服应先核对用户、订单或产品标识，再依据本页明确规则答复。",
    ]
    if long:
        sections.extend(
            f"### 流程记录 {i:02d}\n这是用于稳定测试长文档切分的模拟操作条款 {i:02d}。"
            "处理人员应记录时间、状态与责任角色，不得把本条解释为额外优惠或承诺。"
            for i in range(1, 13)
        )
    sections.extend(["## 补充规则", secondary, "## 版本", "基准版本：2.0.0。"])
    return "\n\n".join(sections) + "\n"


def _find_chunks(chunks: list[str], snippets: list[str]) -> list[int]:
    result: list[int] = []
    for snippet in snippets:
        matches = [index for index, chunk in enumerate(chunks) if snippet in chunk]
        if not matches:
            raise ValueError(f"Ground Truth snippet was not found after splitting: {snippet}")
        result.extend(matches)
    return sorted(set(result))


def generate(*, force: bool = False) -> None:
    if DATASET_PATH.exists() and not force:
        raise FileExistsError(f"Refusing to overwrite {DATASET_PATH}; pass --force explicitly")
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=settings.separators,
    )
    by_name = {row[0]: row for row in DOCS}
    manifest, split_texts, doc_ids = [], {}, {}
    for filename, category, title, primary, secondary, *_ in DOCS:
        content = _document_text(title, primary, secondary, long=filename in LONG_DOCS)
        path = CORPUS_DIR / filename
        path.write_text(content, encoding="utf-8")
        digest = hashlib.md5(content.encode("utf-8")).hexdigest()
        document_id = digest
        chunks = splitter.split_text(content)
        manifest.append({"source": filename, "path": str(path.relative_to(PROJECT_ROOT)),
                         "document_id": document_id, "category": category, "title": title})
        split_texts[filename], doc_ids[filename] = chunks, document_id

    samples = []
    counter = 1
    for filename, category, _title, primary, secondary, q1, q2, type1, type2 in DOCS:
        for number, (question, query_type, fact) in enumerate(
            ((q1, type1, primary), (q2, type2, secondary)), start=1
        ):
            filenames, snippets = [filename], {filename: [fact]}
            if number == 2 and filename in MULTI:
                other = MULTI[filename]
                filenames.append(other)
                snippets[other] = [by_name[other][3]]
                question = f"请比较两份规则：{question}；同时说明{by_name[other][5]}"
                query_type = "multi_document"
            relevant_chunk_ids = []
            for source_name in filenames:
                for chunk_index in _find_chunks(split_texts[source_name], snippets[source_name]):
                    relevant_chunk_ids.append(f"{doc_ids[source_name]}:{chunk_index}")
            difficulty = "hard" if query_type in {"multi_document", "hard_negative", "long_document"} else (
                "easy" if query_type == "exact_match" else "medium"
            )
            samples.append({
                "question_id": f"ENT-{counter:03d}", "question": question,
                "relevant_document_ids": [doc_ids[name] for name in filenames],
                "relevant_chunk_ids": relevant_chunk_ids, "category": category,
                "query_type": query_type, "difficulty": difficulty,
            })
            counter += 1
    payload = {
        "name": "docpilot_enterprise_benchmark_v2", "version": "2.0.0",
        "description": "Deterministic synthetic enterprise retrieval benchmark; not production data.",
        "benchmark_type": "synthetic", "evaluation_level": "document",
        "chunking": {"chunk_size": settings.chunk_size, "chunk_overlap": settings.chunk_overlap,
                     "separators": settings.separators},
        "corpus": manifest, "samples": samples,
    }
    DATASET_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(manifest)} documents and {len(samples)} questions at {DATASET_PATH}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    generate(force=parser.parse_args().force)
