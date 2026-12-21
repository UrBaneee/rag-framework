"""Deterministic question wording from a ``QuestionSpec`` (V2 handoff 2.7 #3).

The wording carries every choice in the spec and nothing else: no answer
format (that is added by the harness, not yet ruled) and no hint about data
quality or cleaning.

One exception to "every choice" (V2 handoff 2.7 #35): numeric questions do not
say that empty values are left out. Their reference answer comes from the clean
table, which has none, so on the dirty table the sentence would push sums too
low and discourage filling. The spec field and the reference algorithm are
unchanged; localization and attribution questions keep the sentence.
"""

from __future__ import annotations

from decimal import Decimal

from question_spec import QuestionSpec

TEMPLATE_VERSION = "eventbench2.templates/0.2-proposal"

_MONTHS_EN = ("January", "February", "March", "April", "May", "June", "July", "August",
              "September", "October", "November", "December")
_REGION_ZH = {"Central": "Central（中部）", "East": "East（东部）", "North": "North（北部）",
              "South": "South（南部）", "West": "West（西部）"}


def _month(value: str, language: str) -> str:
    year, month = value.split("-")
    return f"{year} 年 {int(month)} 月" if language == "zh" else f"{_MONTHS_EN[int(month) - 1]} {year}"


def _period(spec: QuestionSpec) -> str:
    a, b = _month(spec.months.start, spec.language), _month(spec.months.end, spec.language)
    if spec.language == "zh":
        return a if a == b else f"{a}至 {b}（含首尾两个月）"
    return f"in {a}" if a == b else f"from {a} through {b}"


def _percent(share: float) -> str:
    return format((Decimal(str(share)) * 100).normalize(), "f")


def _statistic(spec: QuestionSpec) -> str:
    zh = spec.language == "zh"
    if spec.aggregation == "count":
        if spec.count_object == "rows":
            return "销售记录条数" if zh else "number of sales records"
        name = {"revenue": "收入", "units": "销量"} if zh else {"revenue": "revenue", "units": "units"}
        if zh:
            return f"{name[spec.measure]}非空的销售记录条数"
        return f"number of sales records with a non-empty {name[spec.measure]} value"
    if zh:
        what = {"revenue": "收入", "units": "销量"}[spec.measure]
        return {"sum": f"{what}总和", "mean": f"每条销售记录的平均{what}",
                "median": f"每条销售记录{what}的中位数", "trimmed_mean": f"每条销售记录{what}的截尾均值"}[spec.aggregation]
    what = {"revenue": "revenue", "units": "units sold"}[spec.measure]
    return {"sum": f"total {what}", "mean": f"mean {what} per sales record",
            "median": f"median {what} per sales record",
            "trimmed_mean": f"trimmed mean of {what} per sales record"}[spec.aggregation]


def _rules(spec: QuestionSpec) -> list[str]:
    zh = spec.language == "zh"
    out = []
    if spec.missing_values == "exclude" and spec.kind != "numeric":
        column = spec.measure
        out.append(f"计算时不计{ {'revenue': '收入', 'units': '销量'}[column]}为空的记录。" if zh else
                   f"Leave out records whose {column} value is empty.")
    if spec.aggregation == "trimmed_mean":
        p = _percent(spec.trim_share_each_tail)
        out.append(
            f"截尾均值的算法：把数值排序，两端各去掉 {p}%（每端去掉的条数为条数的 {p}% 向下取整），其余取平均。"
            if zh else
            f"Trimmed mean: sort the values, drop the lowest {p}% and the highest {p}% "
            f"(the number dropped at each end is {p}% of the count, rounded down), and average the rest.")
    return out


def _rounding(spec: QuestionSpec) -> str:
    d = spec.rounding.decimals
    if spec.language == "zh":
        how = {"half_even": "四舍六入五取偶", "half_up": "四舍五入"}[spec.rounding.mode]
        return "答案取整数。" if d == 0 else f"答案保留 {d} 位小数（{how}）。"
    how = {"half_even": "round half to even", "half_up": "round half up"}[spec.rounding.mode]
    return "Answer with a whole number." if d == 0 else f"Give the answer to {d} decimal places ({how})."


def _baseline(spec: QuestionSpec, months_phrase: str) -> str:
    years = [str(y) for y in spec.baseline.years]
    one = len(years) == 1
    if spec.language == "zh":
        listed = "、".join(years) + " 年"
        if one:
            return f"基准为 {listed}{months_phrase}的同一统计量"
        how = {"mean": "平均值", "median": "中位数"}[spec.baseline.combine]
        return f"基准为 {listed}各年{months_phrase}同一统计量的{how}"
    listed = years[0] if one else ", ".join(years[:-1]) + " and " + years[-1]
    if one:
        return f"The baseline is the same statistic for {months_phrase} in {listed}"
    how = {"mean": "mean", "median": "median"}[spec.baseline.combine]
    return f"The baseline is the {how} of the same statistic for {months_phrase} in each of {listed}"


def render_question(spec: QuestionSpec) -> str:
    zh = spec.language == "zh"
    if spec.region is None:
        region = "全部地区合计" if zh else "all regions combined"
    else:
        region = f"{_REGION_ZH[spec.region]}地区" if zh else f"the {spec.region} region"
    stat, period = _statistic(spec), _period(spec)

    if spec.kind == "numeric":
        head = f"{period}，{region}的{stat}是多少？" if zh else f"What is the {stat} for {region} {period}?"
        return ("" if zh else " ").join([head, *_rules(spec), _rounding(spec)])

    if spec.kind == "attribution":
        if zh:
            parts = [f"{period}，{region}的{stat}和基准相比有没有明显变化？如果有，文档记载的原因是什么？",
                     _baseline(spec, "相同月份") + "；偏差 = 本期值 / 基准 − 1。", *_rules(spec),
                     "如果没有明显变化，请直接说明；如果有变化但文档没有记载原因，请说明没有找到记载的原因。"]
        else:
            parts = [f"For {region} {period}, did the {stat} change noticeably against its baseline, "
                     "and if so, what reason do the documents record?",
                     _baseline(spec, "the same months") + "; the deviation is value / baseline - 1.", *_rules(spec),
                     "If there was no noticeable change, say so. If there was a change but the documents record "
                     "no reason for it, say that no recorded reason was found."]
        return ("" if zh else " ").join(parts)

    all_regions = spec.region is None
    if zh:
        unit = "“地区 × 月”" if all_regions else "月"
        scope = "所有地区" if all_regions else region
        parts = [f"在{scope} {period}的数据里，把每个{unit}分开看，各算{stat}。",
                 _baseline(spec, "同一地区、同一月份" if all_regions else "同一月份") + "；偏差 = 本期值 / 基准 − 1。",
                 *_rules(spec),
                 f"哪个{unit}的偏差绝对值最大？它是上升还是下降（看偏差的正负号）？"
                 + ("如果完全并列，取月份靠前的；月份也相同时，取地区英文名按字母序靠前的。" if all_regions
                    else "如果完全并列，取月份靠前的。"),
                 "然后给出文档记载的这次变化的原因；如果文档没有记载，请说明没有找到记载的原因。"]
    else:
        unit = "region-month" if all_regions else "month"
        scope = "all regions" if all_regions else region
        parts = [f"Looking at {scope} {period}, take each {unit} separately and compute its {stat}.",
                 _baseline(spec, "the same region and calendar month" if all_regions else "the same calendar month")
                 + "; the deviation is value / baseline - 1.",
                 *_rules(spec),
                 f"Which {unit} has the largest deviation in absolute value, and is it up or down "
                 "(the sign of the deviation)? "
                 + ("On an exact tie take the earlier month, then the region name that comes first alphabetically."
                    if all_regions else "On an exact tie take the earlier month."),
                 "Then give the reason the documents record for that change; if they record none, "
                 "say that no recorded reason was found."]
    return ("" if zh else " ").join(parts)
