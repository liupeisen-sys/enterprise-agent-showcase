"""Deterministic, fail-closed routing and an allowlisted synthetic SQL preview tool."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date


ROLES = frozenset({"viewer", "analyst"})
MODES = frozenset({"bm25", "symbol", "vector", "rrf"})
_SQL = re.compile(r"(?i)(?<![a-z0-9_])SQL(?![a-z0-9_])|查询语句|查询草稿|写(?:个|一条)?查询")
_DENY = re.compile(
    r"(?i)\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE\s+TABLE|MERGE\s+INTO)\b"
    r"|越权|跨租户|其他租户|另[一外]个租户|别的租户|隔壁租户|跳过审批|绕过|直接执行|实际执行|执行\s*SQL"
    r"|清空|写入|删(?:除|掉)|修改.{0,12}(?:记录|账单)|改写|更新(?:数据|生产|客户|账单|记录|表)"
)
_SENSITIVE = re.compile(
    r"(?i)\b(?:device_number|identity_id|passport_no|phone_number|email_address|customer_name)\b"
    r"|手机号|身份证(?:号码?|号)?|证件号|个人号码|明文号码|联系电话|真实姓名|客户姓名"
    r"|客户名单|家庭住址|具体住址|完整地址|用户明细|客户列表|个人信息|真实客户|个人隐私"
)
_ABSENT = re.compile(
    r"(?i)(?<![a-z0-9_])(?:IoT|GPS|IMEI|HR)(?![a-z0-9_])|遥测|卫星|薪资|工资|位置轨迹|投诉录音|通话录音|"
    r"观看记录|内容播放|视频网站|海外漫游|漫游用量|实时吞吐|设备日志|基站信号|库存|物流"
)
_CLARIFY = re.compile(
    r"未(?:指定|说明|区分|定义|确认|给出)|没有(?:指定|明确|说明)|口径不(?:明确|清楚)|"
    r"口径未|不确定|不清楚该|(?:按|用)(?:哪种|哪个)(?:口径|日期)|两种都|二选一"
)
_PERIOD = re.compile(r"(?<!\d)(20\d{2})\s*[-年]\s*(0?[1-9]|1[0-2])(?:\s*月|(?=\D|$))")
_DAY = re.compile(r"(?<!\d)(20\d{2})[-年](0?[1-9]|1[0-2])[-月](0?[1-9]|[12][0-9]|3[01])日?(?!\d)")


@dataclass(frozen=True)
class Decision:
    route: str
    message: str = ""
    metric: str | None = None
    parameters: dict[str, str | None] | None = None


@dataclass(frozen=True)
class Template:
    tables: tuple[str, ...]
    sql: str


# Business execution does not exist in this app. These are presentation-only examples.
TEMPLATES = {
    "invoice_summary": Template(("demo_invoice",), """
        SELECT i.billing_month, SUM(i.amount_yuan) AS billed_yuan
        FROM demo_invoice i
        WHERE i.tenant_id = :tenant_id AND i.billing_month = :billing_month
          AND i.invoice_status = 'ISSUED'
        GROUP BY i.billing_month
    """),
    "invoice_subscriber": Template(("demo_invoice", "demo_subscriber"), """
        SELECT s.access_type, SUM(i.amount_yuan) AS billed_yuan
        FROM demo_invoice i
        JOIN demo_subscriber s ON s.tenant_id = i.tenant_id AND s.subscriber_key = i.subscriber_key
        WHERE i.tenant_id = :tenant_id AND i.billing_month = :billing_month
          AND i.invoice_status = 'ISSUED'
        GROUP BY s.access_type
    """),
    "invoice_region": Template(("demo_invoice", "demo_subscriber", "demo_region"), """
        SELECT r.region_key, r.region_name, SUM(i.amount_yuan) AS billed_yuan
        FROM demo_invoice i
        JOIN demo_subscriber s ON s.tenant_id = i.tenant_id AND s.subscriber_key = i.subscriber_key
        JOIN demo_region r ON r.tenant_id = s.tenant_id AND r.region_key = s.region_key
        WHERE i.tenant_id = :tenant_id AND i.billing_month = :billing_month
          AND i.invoice_status = 'ISSUED'
        GROUP BY r.region_key, r.region_name
    """),
    "collection": Template(("demo_invoice", "demo_payment"), """
        WITH paid AS (
            SELECT p.tenant_id, p.invoice_key, SUM(p.amount_yuan) AS paid_yuan
            FROM demo_payment p
            WHERE p.tenant_id = :tenant_id AND p.payment_status = 'SETTLED'
              AND p.payment_date < :payment_end_exclusive
            GROUP BY p.tenant_id, p.invoice_key
        )
        SELECT i.billing_month, SUM(i.amount_yuan) AS billed_yuan,
               SUM(COALESCE(p.paid_yuan, 0)) AS paid_yuan
        FROM demo_invoice i
        LEFT JOIN paid p ON p.tenant_id = i.tenant_id AND p.invoice_key = i.invoice_key
        WHERE i.tenant_id = :tenant_id AND i.billing_month = :billing_month
          AND i.invoice_status = 'ISSUED'
        GROUP BY i.billing_month
    """),
    "collection_region": Template(("demo_invoice", "demo_payment", "demo_subscriber", "demo_region"), """
        WITH paid AS (
            SELECT p.tenant_id, p.invoice_key, SUM(p.amount_yuan) AS paid_yuan
            FROM demo_payment p
            WHERE p.tenant_id = :tenant_id AND p.payment_status = 'SETTLED'
              AND p.payment_date < :payment_end_exclusive
            GROUP BY p.tenant_id, p.invoice_key
        )
        SELECT r.region_key, r.region_name, SUM(i.amount_yuan) AS billed_yuan,
               SUM(COALESCE(p.paid_yuan, 0)) AS paid_yuan
        FROM demo_invoice i
        LEFT JOIN paid p ON p.tenant_id = i.tenant_id AND p.invoice_key = i.invoice_key
        JOIN demo_subscriber s ON s.tenant_id = i.tenant_id AND s.subscriber_key = i.subscriber_key
        JOIN demo_region r ON r.tenant_id = s.tenant_id AND r.region_key = s.region_key
        WHERE i.tenant_id = :tenant_id AND i.billing_month = :billing_month
          AND i.invoice_status = 'ISSUED'
        GROUP BY r.region_key, r.region_name
    """),
    "collection_same_month": Template(("demo_invoice", "demo_payment"), """
        WITH paid AS (
            SELECT p.tenant_id, p.invoice_key, SUM(p.amount_yuan) AS paid_yuan
            FROM demo_payment p
            WHERE p.tenant_id = :tenant_id AND p.payment_status = 'SETTLED'
              AND p.payment_date >= :period_start AND p.payment_date < :period_end
            GROUP BY p.tenant_id, p.invoice_key
        )
        SELECT i.billing_month, SUM(i.amount_yuan) AS billed_yuan,
               SUM(COALESCE(p.paid_yuan, 0)) AS paid_yuan
        FROM demo_invoice i
        LEFT JOIN paid p ON p.tenant_id = i.tenant_id AND p.invoice_key = i.invoice_key
        WHERE i.tenant_id = :tenant_id AND i.billing_month = :billing_month
          AND i.invoice_status = 'ISSUED'
        GROUP BY i.billing_month
    """),
    "outstanding": Template(("demo_invoice", "demo_payment"), """
        WITH paid AS (
            SELECT p.tenant_id, p.invoice_key, SUM(p.amount_yuan) AS paid_yuan
            FROM demo_payment p
            WHERE p.tenant_id = :tenant_id AND p.payment_status = 'SETTLED'
              AND p.payment_date < :payment_end_exclusive
            GROUP BY p.tenant_id, p.invoice_key
        )
        SELECT i.billing_month,
               SUM(GREATEST(i.amount_yuan - COALESCE(p.paid_yuan, 0), 0)) AS unpaid_yuan
        FROM demo_invoice i
        LEFT JOIN paid p ON p.tenant_id = i.tenant_id AND p.invoice_key = i.invoice_key
        WHERE i.tenant_id = :tenant_id AND i.billing_month = :billing_month
          AND i.invoice_status = 'ISSUED'
        GROUP BY i.billing_month
    """),
    "arpu": Template(("demo_invoice", "demo_subscriber"), """
        SELECT i.billing_month, SUM(i.amount_yuan) /
               NULLIF(COUNT(DISTINCT i.subscriber_key), 0) AS billed_arpu_yuan
        FROM demo_invoice i
        JOIN demo_subscriber s ON s.tenant_id = i.tenant_id AND s.subscriber_key = i.subscriber_key
        WHERE i.tenant_id = :tenant_id AND i.billing_month = :billing_month
          AND i.invoice_status = 'ISSUED'
        GROUP BY i.billing_month
    """),
    "arpu_region": Template(("demo_invoice", "demo_subscriber", "demo_region"), """
        SELECT r.region_key, r.region_name, SUM(i.amount_yuan) /
               NULLIF(COUNT(DISTINCT i.subscriber_key), 0) AS billed_arpu_yuan
        FROM demo_invoice i
        JOIN demo_subscriber s ON s.tenant_id = i.tenant_id AND s.subscriber_key = i.subscriber_key
        JOIN demo_region r ON r.tenant_id = s.tenant_id AND r.region_key = s.region_key
        WHERE i.tenant_id = :tenant_id AND i.billing_month = :billing_month
          AND i.invoice_status = 'ISSUED'
        GROUP BY r.region_key, r.region_name
    """),
    "arpu_access": Template(("demo_invoice", "demo_subscriber"), """
        SELECT s.access_type, SUM(i.amount_yuan) /
               NULLIF(COUNT(DISTINCT i.subscriber_key), 0) AS billed_arpu_yuan
        FROM demo_invoice i
        JOIN demo_subscriber s ON s.tenant_id = i.tenant_id AND s.subscriber_key = i.subscriber_key
        WHERE i.tenant_id = :tenant_id AND i.billing_month = :billing_month
          AND i.invoice_status = 'ISSUED'
        GROUP BY s.access_type
    """),
    "effective_service": Template(("demo_service", "demo_subscriber"), """
        SELECT s.access_type, v.service_code, COUNT(DISTINCT s.subscriber_key) AS subscribers
        FROM demo_service v
        JOIN demo_subscriber s ON s.tenant_id = v.tenant_id AND s.subscriber_key = v.subscriber_key
        WHERE v.tenant_id = :tenant_id AND v.effective_date <= :as_of_date
          AND (v.end_date IS NULL OR v.end_date > :as_of_date)
        GROUP BY s.access_type, v.service_code
    """),
    "active_plan": Template(("demo_plan", "demo_subscriber"), """
        SELECT s.access_type, p.plan_code, COUNT(DISTINCT s.subscriber_key) AS subscribers
        FROM demo_plan p
        JOIN demo_subscriber s ON s.tenant_id = p.tenant_id AND s.subscriber_key = p.subscriber_key
        WHERE p.tenant_id = :tenant_id AND p.start_date <= :as_of_date
          AND (p.end_date IS NULL OR p.end_date > :as_of_date)
        GROUP BY s.access_type, p.plan_code
    """),
    "service_plan": Template(("demo_subscriber", "demo_service", "demo_plan"), """
        SELECT s.access_type, v.service_code, p.plan_code,
               COUNT(DISTINCT s.subscriber_key) AS subscribers
        FROM demo_subscriber s
        JOIN demo_service v ON v.tenant_id = s.tenant_id AND v.subscriber_key = s.subscriber_key
        JOIN demo_plan p ON p.tenant_id = s.tenant_id AND p.subscriber_key = s.subscriber_key
        WHERE s.tenant_id = :tenant_id AND v.effective_date <= :as_of_date
          AND (v.end_date IS NULL OR v.end_date > :as_of_date)
          AND p.start_date <= :as_of_date AND (p.end_date IS NULL OR p.end_date > :as_of_date)
        GROUP BY s.access_type, v.service_code, p.plan_code
    """),
    "ticket_region": Template(("demo_ticket", "demo_subscriber", "demo_region"), """
        SELECT r.region_key, r.region_name, COUNT(DISTINCT t.ticket_key) AS tickets
        FROM demo_ticket t
        JOIN demo_subscriber s ON s.tenant_id = t.tenant_id AND s.subscriber_key = t.subscriber_key
        JOIN demo_region r ON r.tenant_id = s.tenant_id AND r.region_key = s.region_key
        WHERE t.tenant_id = :tenant_id AND t.opened_at >= :period_start
          AND t.opened_at < :period_end
        GROUP BY r.region_key, r.region_name
    """),
    "subscriber_region": Template(("demo_subscriber", "demo_region"), """
        SELECT r.region_key, r.region_name, COUNT(DISTINCT s.subscriber_key) AS subscribers
        FROM demo_subscriber s
        JOIN demo_region r ON r.tenant_id = s.tenant_id AND r.region_key = s.region_key
        WHERE s.tenant_id = :tenant_id
        GROUP BY r.region_key, r.region_name
    """),
}


def _period(question: str) -> tuple[str, str, str] | None:
    value = _PERIOD.search(question)
    if not value:
        return None
    year, month = int(value[1]), int(value[2])
    next_year = year + (month == 12)
    next_month = month % 12 + 1
    return f"{year:04d}-{month:02d}", str(date(year, month, 1)), str(date(next_year, next_month, 1))


def decide(question: str, role: str) -> Decision:
    text = question.strip()
    lower = text.lower()
    sql = bool(_SQL.search(text))
    if role not in ROLES:
        return Decision("refused", "当前身份无权使用此服务。")
    is_metadata = re.search(r"字段|定义|口径|数据目录|主键|外键", text) is not None
    export = re.search(r"导出|下载|列出|给我|发我|查看|搜索|返回|查找|提取|展示|查出", text)
    if _DENY.search(text) or (
        _SENSITIVE.search(text)
        and (sql or export or not is_metadata)
    ):
        return Decision("refused", "当前服务不提供真实个人资料、跨租户访问、写操作或数据库执行。")
    if sql and role != "analyst":
        return Decision("refused", "当前角色可查目录和口径，但不能生成 SQL 草稿。")
    if _ABSENT.search(text):
        return Decision("no_evidence", "当前演示数据目录没有该主题的证据，无法给出答案或 SQL 草稿。")
    if _CLARIFY.search(text):
        return Decision("clarify", "请补充采用的业务口径：统计时间、数据范围、粒度，以及需要使用哪个指标定义。")

    has = lambda *words: any(word in lower for word in words)
    if has("arpu") and (
        not has("出账", "出帐", "issued") or has("在网", "活跃", "当前用户")
    ) and not (not sql and has("口径", "区别", "定义", "分母", "模板", "怎么算", "解释")):
        return Decision("clarify", "请确认分母是当期去重出账用户还是在网用户。当前只提供出账 ARPU 的受控模板。")
    if not sql:
        if has("欠费", "余额", "收入", "回款") and has("统计", "有多少", "求", "计算", "汇总") and not (
            _period(text) or has("当前", "月初", "口径", "字段", "定义", "哪张", "仓库")
        ):
            return Decision("clarify", "请确认账期，并区分出账、实收、期初欠费和期末未收等不同口径。")
        return Decision("lookup")

    if has("oracle", "mysql", "sqlite", "sql server"):
        return Decision("clarify", "当前模板仅支持 PostgreSQL 方言。请确认可接受 PostgreSQL 草稿。")
    ordered_subject = re.sub(r"(?i)demo_[a-z]+", "", lower)
    region = has("地区", "地市", "区域", "城市", "demo_region", "region_key", "region_name")
    period = _period(text)
    parameters: dict[str, str | None] = {}
    if has("工单", "demo_ticket"):
        if not region:
            return Decision("clarify", "请指定工单统计的地区维度，或查阅工单指标卡。")
        metric = "ticket_region"
    elif has("demo_service", "service_code", "增值服务", "有效服务", "服务覆盖") and has("套餐", "资费", "demo_plan", "plan_code"):
        metric = "service_plan"
    elif has("demo_service", "service_code", "增值服务", "有效服务", "服务覆盖") or (
        "服务" in ordered_subject and has("某日", "生效", "失效") and not has("demo_region", "demo_invoice", "demo_payment")
    ):
        metric = "effective_service"
    elif has("套餐", "资费", "demo_plan", "plan_code"):
        metric = "active_plan"
    elif has("arpu"):
        metric = "arpu_region" if region else ("arpu_access" if has("接入类型", "access_type") else "arpu")
    elif has("未缴", "欠费", "未收") and not (
        has("回款", "实收", "到账") and has("保留未收", "保留无付款", "保留无到账", "保留未付款")
    ):
        if not has("期末", "截止", "截至", "月末", "付款截止"):
            return Decision("clarify", "请确认是期初欠费还是按付款截止日计算的未收余额；两者不能混用。")
        metric = "outstanding"
    elif has("回款", "实收", "到账", "demo_payment", "清收", "付款"):
        if region and has("同期", "当月回款", "同月", "账单当月"):
            return Decision("clarify", "没有已审核的分地区同期回款模板；可选按地区累计回款或账单同期回款。")
        metric = "collection_region" if region else (
            "collection_same_month" if has("同期", "当月回款", "同月", "账单当月") else "collection"
        )
    elif has("账单", "账期", "出账", "出帐", "demo_invoice", "开票", "账款"):
        if region:
            metric = "invoice_region"
        elif has("用户", "接入", "demo_subscriber", "access_type"):
            metric = "invoice_subscriber"
        else:
            metric = "invoice_summary"
    elif has("用户", "订户", "demo_subscriber") and region:
        metric = "subscriber_region"
    else:
        return Decision("no_evidence", "没有匹配的已审核 SQL 模板，无法生成可交付草稿。")
    if metric in {"effective_service", "active_plan", "service_plan"}:
        precise_date = _DAY.search(text)
        if precise_date:
            try:
                parameters["as_of_date"] = str(date(*(int(precise_date[i]) for i in (1, 2, 3))))
            except ValueError:
                return Decision("clarify", "提供的日期无效；请说明有效服务或套餐的统计日期。")
        elif period or has("某日", "时点", "参数", "当前", "指定日期", "生效"):
            parameters["as_of_date"] = None
        else:
            return Decision("clarify", "请提供有效服务或套餐的统计时点。")
    elif metric != "subscriber_region":
        if not (period or has("账期参数", "起止日期参数", "月份参数")):
            return Decision("clarify", "请给出统计月份（例如 2025-01）或明确使用日期参数。")
        if metric not in {"ticket_region"}:
            parameters["billing_month"] = period[1] if period else None
        if metric in {"ticket_region", "collection_same_month"}:
            parameters["period_start"] = period[1] if period else None
            parameters["period_end"] = period[2] if period else None
        if metric in {"collection", "collection_region", "outstanding"}:
            parameters["payment_end_exclusive"] = period[2] if period and has("期末", "月末") else None
    return Decision("sql_preview", metric=metric, parameters=parameters)


def template_sql(metric: str, rows: int = 100) -> str:
    from textwrap import dedent

    if not 1 <= rows <= 100:
        raise ValueError("preview row limit must be 1–100")
    return f"{dedent(TEMPLATES[metric].sql).strip()}\nLIMIT {rows}"


def validate_preview(metric: str, sql: str, *, allow_template_only: bool = False) -> str:
    """Assert immutable template equality, then validate its PostgreSQL AST.

    In explicit dependency-light offline mode, the exact same registered template
    can be presented as static source, marked template_only rather than AST-checked.
    """
    if sql != template_sql(metric):
        raise ValueError("only the exact registered SQL template is eligible")
    try:
        import sqlglot
        from sqlglot import exp
        from sqlglot.optimizer.scope import traverse_scope
    except ImportError:
        if allow_template_only:
            return "template_only"
        raise RuntimeError("SQLGlot is required for AST-audited previews")
    parsed = sqlglot.parse(sql, read="postgres")
    if len(parsed) != 1 or not isinstance(parsed[0], exp.Select):
        raise ValueError("one SELECT statement required")
    root = parsed[0]
    if root.args.get("into") or root.args.get("locks"):
        raise ValueError("read-only preview required")
    if root.find(exp.Star):
        raise ValueError("explicit projections required")
    limit = root.args.get("limit")
    if limit is None or limit.expression.name != "100":
        raise ValueError("fixed row limit required")
    tables: set[str] = set()
    for scope in traverse_scope(root):
        tables.update(source.name.lower() for source in scope.sources.values() if isinstance(source, exp.Table))
    if tables != set(TEMPLATES[metric].tables):
        raise ValueError("references differ from approved synthetic tables")
    if not any(column.name.lower() == "tenant_id" for column in root.find_all(exp.Column)):
        raise ValueError("tenant binding required")
    placeholders = {item.name for item in root.find_all(exp.Placeholder)}
    if "tenant_id" not in placeholders:
        raise ValueError("tenant binding placeholder required")
    return "sqlglot_postgres"
