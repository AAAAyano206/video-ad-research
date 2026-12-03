"""Render offline paint timings from the audited job and delivery receipts."""
from html import escape


def _table(headings, rows):
    columns = "".join(f'<th scope="col">{escape(label)}</th>' for label in headings)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>"
        for row in rows
    )
    return f'<div class="table-scroll"><table class="cost-table"><thead><tr>{columns}</tr></thead><tbody>{body}</tbody></table></div>'


def _bar(label, value, maximum, kind=""):
    return (
        f'<div class="timing-row"><span>{escape(label)}</span>'
        f'<strong class="timing-number">{value:g} 秒</strong>'
        '<div class="timing-track" aria-hidden="true">'
        f'<span class="timing-fill {kind}" style="width:{100 * value / maximum:.1f}%"></span></div></div>'
    )


def render_cost(audit: dict, canonical: dict, decode: dict, direct: dict) -> str:
    control = audit["direct_h3_controls"]
    paint = audit["released_paint"]
    timing = paint["decode_seconds"]
    baseline_time = control["details"]["median_s"]
    decode_time = timing["median_s"]
    faster = paint["median_task_time_reduction_pct"]
    difference = paint["median_task_seconds_delta_vs_direct"]
    then = paint["earlier_shared_basis_render_wall_s"]
    minutes, seconds = divmod(then, 60)
    count = timing["count"]
    baseline_n = control["details"]["count"]
    direct_w, direct_h = control["model_resolution"]
    video = paint["video"]
    direct_size = f"{direct_w}×{direct_h}"
    paint_size = f"{video['width']}×{video['height']}"
    new_calls = paint["variant_text_to_video_calls"]
    master_calls = direct["model_calls"]["master"]
    evaluation_calls = direct["model_calls"]["evaluation_only"]
    avoided = count - new_calls
    basis = paint["shared_basis_encode_seconds"]
    group_count = paint["hypit_build_count_including_master"]
    local_count = canonical["hypit_local_operations"]
    outside_count = canonical["hypit_external_provider_requests"]
    hypit_seconds = paint["hypit_build_seconds_summed_including_master"]
    chart = "".join((
        _bar(f"原 H3 直生 · {baseline_n} 条 · {direct_size}", baseline_time, baseline_time, "direct-fill"),
        _bar(f"换漆 VAE 解码 · {count} 条 · {paint_size}", decode_time, baseline_time),
    ))

    stages = _table(("阶段", "规模", "实测耗时", "计时范围"), (
        ("共享基础编码", f"{basis['count']} 次", f"{basis['sum_s']:.3f} 任务秒", "母版与车漆、光色参考的共享准备"),
        ("中性对照解码", "1 次", f"{paint['shared_basis_neutral_decode_seconds']:.3f} 秒", "建立同母版的中性参考"),
        ("最终批次逐条解码", f"{count} 条", f"{timing['sum_s']:.3f} 任务秒", "各条解码耗时相加，工位可并行"),
        ("较早一轮百条处理", f"{count} 条", f"{int(minutes)} 分 {seconds:.3f} 秒", "已有共享基础到初轮处理完成的实际经过时间，后续选片、交付和筛查另计"),
        ("最终 Hypit 构建", f"{group_count} 批 · 母版加 {count} 条变体", f"{hypit_seconds:.3f} 构建秒", f"各批构建时间相加，构建有并行。{local_count} 项本地操作，{outside_count} 次外部调用"),
    ))
    call_rows = _table(("文生视频请求范围", "逐条直生方案", "实测派生方案"), (
        (f"仅 {count} 条变体", f"{count} 次", f"{new_calls} 次"),
        ("含同一条母版", f"{count + master_calls} 次", f"{new_calls + master_calls} 次"),
    ))
    direct_names = {"direct-red": "红色直生", "direct-blue": "蓝色直生", "direct-green": "绿色直生"}
    control_rows = _table(("独立对照", "原生分辨率", "模型阶段", "提交至取回"), (
        (direct_names.get(key, key), f"{row['width']}×{row['height']}",
         f"{row['remote_elapsed_seconds']:.3f} 秒", f"{row['submit_poll_fetch_seconds']:.3f} 秒")
        for key, row in direct["outputs"].items() if row["role"] == "evaluation_only"
    ))
    decode_rows = _table(("样片编号", "车漆", "光色", "研究工位", "VAE 解码"), (
        (order["id"], order["paint_zh"], order["light_zh"], order["vae_decode"]["worker"],
         f"{order['vae_decode']['seconds']:.3f} 秒") for order in decode["orders"]
    ))
    group_rows = _table(("构建批次", "视频数", "本地操作", "外部调用", "该批耗时"), (
        ("母版" if row["name"] == "mother" else row["name"], len(row["targets"]), row["local_operations"],
         row["external_provider_requests"], f"{row['build_wall_s']:.3f} 秒") for row in canonical["hypit_builds"]
    ))

    return f"""
      <div class="cost-summary">
        <article class="cost-metric"><strong>{difference:.2f} 秒</strong><span>单条模型阶段中位差</span></article>
        <article class="cost-metric"><strong>{faster:.1f}%</strong><span>较直生模型阶段少用的时间</span></article>
        <article class="cost-metric"><strong>{avoided} 次</strong><span>相对逐条直生少发的文生视频请求</span></article>
      </div>
      <section class="cost-block" aria-label="单条模型阶段">
        <h3>单条模型阶段</h3>
        <div class="timing-bars">{chart}</div>
        <p class="small">VAE 解码平均 <strong>{timing['mean_s']:.3f} 秒</strong>，样本范围 {timing['range_s'][0]:.3f}–{timing['range_s'][1]:.3f} 秒。直生对照从提交到取回的中位数为 {control['request_to_download']['median_s']:.3f} 秒。</p>
        <p class="cost-note">两组均为 {control['seconds']} 秒、{video['frames']} 帧。{faster:.1f}% 比较的是上面两道模型工序的中位数。分辨率和处理路径各有差异，母版与参考准备、Hypit 交付和审片另计。</p>
      </section>
      <section class="cost-block" aria-label="百条处理耗时">
        <h3>从共享准备到 Hypit 实际交付</h3>
        {stages}
        <p class="small">任务秒和构建秒是各条或各批的时间之和。较早一轮的实际经过时间对应单独的处理区间，各行无法相加得出整批交付的经过时间。</p>
      </section>
      <section class="cost-block" aria-label="调用量和结算费用">
        <h3>调用量与结算费用</h3>
        {call_rows}
        <p class="small">逐条直生按每条样片发起一次请求计算，表内只计母版和变体订单。共享参考的制作与 {evaluation_calls} 条独立评估对照单列。解码与 Hypit 均有实测耗时。</p>
        <p class="cost-note"><strong>金额和可计费 token 待结算回执。</strong> 当前可核对的是工序耗时和调用量。ModelArts 费用按实际收费时长和工位费率核算，另计新参考图、交付及存储费用。</p>
      </section>
      <details class="cost-details"><summary>展开 {baseline_n} 条原 H3 直生对照</summary>{control_rows}</details>
      <details class="cost-details"><summary>展开 {count} 条 VAE 解码记录</summary>{decode_rows}</details>
      <details class="cost-details"><summary>展开 {group_count} 批 Hypit 交付记录</summary>{group_rows}</details>
      <p class="small"><a href="assets/paint-cost.json">打开核算数据与回执指纹</a></p>
    """
