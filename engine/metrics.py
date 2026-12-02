"""
推理引擎的几个核心指标。

    TTFT  Time To First Token：请求到达 → 第一个输出 token。用户"等多久才开始看到回复"
    TPOT  Time Per Output Token：之后每个 token 的平均间隔。用户感受到的"打字速度"
    最大卡顿  相邻两个 token 之间最长的间隔。被抢占、或被长 prefill 挡住时会变大
    吞吐量    所有请求生成的 token 总数 / 总耗时。服务器整体的效率

几个计数（确定性的，没有噪声）：
    抢占次数      请求被收回块的次数
    重算 token 数  抢占时丢掉的 KV（如果开了 prefix cache，回来时可能又命中，不一定真要重算）
    计算 token 数  一共送进模型算了多少 token——真正的计算量
    命中 token 数  直接从 prefix cache 拿到 KV、不用算的 token 数
"""
from statistics import mean


def request_metrics(req):
    times = req.token_times
    ttft = times[0] - req.arrival_time
    gaps = [b - a for a, b in zip(times, times[1:])]
    return {
        "ttft": ttft,
        "tpot": mean(gaps) if gaps else 0.0,
        "max_gap": max(gaps) if gaps else 0.0,
    }


def summarize(requests, total_time):
    per_req = [request_metrics(r) for r in requests]
    total_tokens = sum(len(r.output_ids) for r in requests)
    return {
        "平均 TTFT (ms)": 1000 * mean(m["ttft"] for m in per_req),
        "最大 TTFT (ms)": 1000 * max(m["ttft"] for m in per_req),
        "平均 TPOT (ms)": 1000 * mean(m["tpot"] for m in per_req),
        "最大卡顿 (ms)": 1000 * max(m["max_gap"] for m in per_req),
        "吞吐量 (tok/s)": total_tokens / total_time,
        "总轮次": max(r.finish_step for r in requests),
        "抢占次数": sum(r.num_preempted for r in requests),
        "重算 token 数": sum(r.num_recomputed for r in requests),
        "计算 token 数": sum(r.num_scheduled for r in requests),
        "命中 token 数": sum(r.num_cached for r in requests),
    }


def print_comparison(results):
    """results: {方案名: summarize(...) 的结果}，并排打印。"""
    names = list(results)
    keys = list(results[names[0]])
    print(f"{'指标':<14}" + "".join(f"{n:>14}" for n in names))
    for key in keys:
        cells = []
        for n in names:
            v = results[n][key]
            cells.append(f"{v:>14.1f}" if isinstance(v, float) else f"{v:>14}")
        print(f"{key:<14}" + "".join(cells))
