import { fmtDuration, fmtTimestamp } from "./format.js";

export const IN_PROGRESS_STATUSES =
  "receiving,assembling,uploading_dataset,waiting_dataset,pushing_kernel,waiting_kernel,cancel_requested,downloading_output";

export const KAGGLE_USERNAME_PATTERN = /^[A-Za-z0-9_-]+$/;

const STATUS_META = {
  receiving: { label: "接收中", tone: "info", live: true },
  assembling: { label: "组装中", tone: "info", live: true },
  queued: { label: "排队中", tone: "warn", live: false },
  uploading_dataset: { label: "上传数据集", tone: "info", live: true },
  waiting_dataset: { label: "等待数据集", tone: "warn", live: true },
  pushing_kernel: { label: "提交训练", tone: "info", live: true },
  waiting_kernel: { label: "等待 Kaggle", tone: "info", live: true },
  cancel_requested: { label: "停止中", tone: "warn", live: true },
  downloading_output: { label: "拉取结果", tone: "info", live: true },
  complete: { label: "已完成", tone: "ok", live: false },
  canceled: { label: "已取消", tone: "neutral", live: false },
  failed: { label: "失败", tone: "bad", live: false },
};

export function normalizePage(page, keyViewAllowed = null) {
  if (keyViewAllowed === false && page === "accounts") return "runtime";
  return ["runtime", "accounts", "users"].includes(page) ? page : "runtime";
}

export function buildJobListParams({ limit = 50, status = "all", search = "", owner = null } = {}) {
  const params = new URLSearchParams({ limit: String(Number(limit) || 50) });
  if (status === "in_progress") {
    params.set("status", IN_PROGRESS_STATUSES);
  } else if (status && status !== "all") {
    params.set("status", status);
  }
  const query = String(search || "").trim();
  if (query) params.set("q", query);
  if (owner !== null && owner !== undefined && owner !== "") {
    params.set("owner", String(owner));
  }
  return params;
}

export function statusMeta(status) {
  const key = String(status || "");
  if (Object.hasOwn(STATUS_META, key)) return STATUS_META[key];
  return { label: key || "-", tone: "neutral", live: false };
}

export function statusLabel(status) {
  return statusMeta(status).label;
}

export function cacheState(job) {
  if (job.dataset_cache_hit) return { label: "缓存命中", tone: "ok" };
  if (job.dataset_upload_state === "accepted" && job.status === "waiting_dataset") {
    return { label: "已上传·待核验", tone: "warn" };
  }
  if (job.relay_input_received) return { label: "已接收", tone: "neutral" };
  if (job.dataset_upload_required === false) return { label: "免上传", tone: "ok" };
  return { label: "需上传", tone: "neutral" };
}

export function credentialSourceLabel(source) {
  const map = {
    api_token: "API Token",
    username_key: "旧版密钥",
    config_dir: "配置文件",
  };
  return Object.hasOwn(map, source) ? map[source] : source || "-";
}

export function downloadReason(job) {
  const reason = String(job.download_unavailable_reason || "");
  const map = {
    "job is not complete": job.status === "failed" ? "任务失败" : "等待完成",
    "artifact path is missing": "无产物记录",
    "artifact file is missing": "文件不存在",
    "artifact file is inaccessible": "文件不可访问",
    "artifact path is not a file": "产物路径异常",
  };
  return Object.hasOwn(map, reason) ? map[reason] : reason || "暂无产物";
}

export function datasetUnavailableLabel(code) {
  const map = {
    not_ready: { short: "提交包未就绪", detail: "提交包尚未接收完成" },
    expired: { short: "提交包已过期", detail: "提交包已过期清理" },
    missing: { short: "未保留提交包", detail: "未保留提交包（可能复用了云端数据）" },
    invalid: { short: "提交包校验失败", detail: "提交包校验失败" },
    inaccessible: { short: "提交包暂不可用", detail: "提交包暂时无法访问" },
  };
  return Object.hasOwn(map, code)
    ? map[code]
    : { short: "提交包不可用", detail: "提交包不可用" };
}

export function artifactFilename(job) {
  return job.artifact_filename || `${job.job_id}-artifacts.zip`;
}

export function canCancelJob(job) {
  return !["complete", "failed", "canceled"].includes(String(job.status || "")) && !job.cancel_requested;
}

export function canDeleteJob(job) {
  return ["failed", "canceled"].includes(job.status);
}

export function canRestartDatasetRecheck(job) {
  return (
    job.status === "waiting_dataset" &&
    job.dataset_recheck_state === "exhausted" &&
    !job.cancel_requested_at
  );
}

export function trainingReport(job) {
  let payload = job.kernel_status;
  if (typeof payload === "string") {
    try {
      payload = JSON.parse(payload);
    } catch (_) {
      return null;
    }
  }
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) return null;

  const isPercent = (v) => typeof v === "number" && Number.isFinite(v) && v >= 0 && v <= 100;
  const isInt = (v) => Number.isSafeInteger(v) && v >= 0;

  if (payload.phase) {
    if (
      payload.backend !== "patchcore" ||
      typeof payload.phase_label !== "string" ||
      !payload.phase_label.trim() ||
      !isPercent(payload.phase_progress) ||
      !isInt(payload.phase_index) ||
      payload.phase_index < 1 ||
      !isInt(payload.phase_count) ||
      payload.phase_count < payload.phase_index ||
      !isInt(payload.phase_current) ||
      !isInt(payload.phase_total) ||
      (payload.phase_total > 0 && payload.phase_current > payload.phase_total)
    ) {
      return null;
    }
    return {
      stage: "Kaggle 执行中",
      text: `阶段 ${payload.phase_index}/${payload.phase_count} · ${payload.phase_label}`,
      percent: payload.phase_progress,
      scope: "当前阶段进度",
    };
  }

  if (isInt(payload.epoch) && isInt(payload.epochs) && payload.epochs > 0 && payload.epoch <= payload.epochs) {
    return {
      stage: payload.epoch === payload.epochs ? "等待收尾" : "训练中",
      text: `${payload.epoch} / ${payload.epochs} 轮`,
      percent: (payload.epoch / payload.epochs) * 100,
      scope: "训练轮次",
    };
  }

  if (payload.epoch != null || payload.epochs != null) return null;

  if (isPercent(payload.remote_progress)) {
    return {
      stage: "Kaggle 执行中",
      text: "已收到执行进度",
      percent: payload.remote_progress,
      scope: "Kaggle 执行进度",
    };
  }
  return null;
}

export function jobProgress(job) {
  const report = trainingReport(job);
  const result = { stage: statusLabel(job.status), text: "", percent: null, scope: "" };

  if (["failed", "canceled", "complete", "cancel_requested", "downloading_output"].includes(job.status)) {
    if (report) result.text = `上次回报：${report.text}`;
    else if (job.status === "downloading_output") result.text = "正在拉取并校验训练结果";
    return result;
  }

  if (job.status !== "waiting_kernel") {
    const hints = {
      receiving: "正在接收提交包",
      assembling: "正在校验提交包",
      queued: "等待调度",
      uploading_dataset: "正在上传数据集",
      waiting_dataset: "等待数据集就绪",
      pushing_kernel: "正在提交训练脚本",
    };
    result.text = Object.hasOwn(hints, job.status) ? hints[job.status] : "";
    return result;
  }

  if (report) return report;

  const remote = String(job.kernel_status || "").trim().toLowerCase();
  if (/^(?:kernelworkerstatus\.)?running$/.test(remote)) result.stage = "Kaggle 执行中";
  else if (/^(?:kernelworkerstatus\.)?(queued|pending)$/.test(remote)) result.stage = "等待 Kaggle 启动";
  else if (/^(?:kernelworkerstatus\.)?(complete|completed|succeeded)$/.test(remote)) result.stage = "等待拉取结果";
  result.text = "等待训练进度回报";
  return result;
}

export function failureSummary(job) {
  const raw = String(job.error || "").trim();
  if (job.status !== "failed") return { title: raw, suggestion: "", recognized: false };

  const rules = [
    [
      /upload timed out: incomplete after (\d+) hours|upload expired after inactivity/i,
      "上传接收超时",
      "未在期限内完成上传，请检查网络后重新提交。",
    ],
    [
      /CUDA out of memory|torch\.cuda\.OutOfMemoryError|CUDA error: out of memory/i,
      "GPU 显存不足",
      "可尝试减小 batch size 或输入图像尺寸。",
    ],
    [
      /(?:GPU|accelerator)[^\n]*(?:quota|hours)[^\n]*(?:exhausted|exceeded|insufficient)|(?:exceeded|exhausted)[^\n]*(?:GPU|accelerator)[^\n]*quota/i,
      "GPU 额度不足",
      "等待额度恢复，或切换至仍有额度的账号。",
    ],
    [
      /dataset upload failed|failed to upload (?:the )?dataset|上传数据集失败|数据集上传失败/i,
      "数据集上传失败",
      "请检查数据集文件、网络状态或 Kaggle 账号权限。",
    ],
    [
      /No space left on device|not enough (?:free )?disk space|磁盘空间不足/i,
      "磁盘空间不足",
      "请结合原始错误确认是 Relay 还是 Kaggle 空间不足。",
    ],
    [
      /\b401\s+(?:Client Error|Unauthorized)|\b403\s+(?:Client Error|Forbidden)|authentication failed|permission denied/i,
      "认证或权限失败",
      "请检查 Kaggle 凭据是否有效以及资源访问权限。",
    ],
    [
      /Kernel wait timed out/i,
      "等待 Kaggle 状态超时",
      "建议先确认 Kaggle 上的实际运行状态，再决定是否重试。",
    ],
    [
      /Dataset wait timed out/i,
      "等待数据集就绪超时",
      "建议检查 Kaggle 数据集的处理状态。",
    ],
  ];

  const match = rules.find(([pattern]) => pattern.test(raw));
  return match
    ? { title: match[1], suggestion: match[2], recognized: true }
    : { title: raw || "未提供失败原因，请查看日志", suggestion: "", recognized: false };
}

export function datasetRecheckText(job) {
  if (!["waiting_dataset", "queued"].includes(job.status)) return "";
  const progress = job.dataset_verification || {};
  const prefix =
    Number.isInteger(progress.total_files) && progress.total_files > 0
      ? `v${progress.version_number} 已核验 ${progress.verified_files}/${progress.total_files} 个文件 · `
      : "";

  if (job.dataset_recheck_state === "scheduled") {
    return `${prefix}下次自动检查 ${fmtTimestamp(job.dataset_recheck_at)}（无需重传）`;
  }
  if (job.dataset_recheck_state === "checking") {
    return `${prefix}正在核验原数据集版本（不重复上传）`;
  }
  if (job.dataset_recheck_state === "exhausted") {
    return "自动核验已超 24 小时，需要手动恢复";
  }
  if (job.dataset_recheck_state === "blocked") {
    return "自动核验已暂停，请人工检查错误原因";
  }
  return "";
}

export function stopDetails(job) {
  const details = job.stop_details;
  return details && typeof details === "object" && !Array.isArray(details) && Object.keys(details).length
    ? details
    : null;
}

const STOP_REASON_LABELS = {
  training_stopped: "训练已结束，等待收尾",
  early_stopping: "提前停止（正常早停）",
  epochs_completed: "已跑完设定轮数",
  time_budget: "达到训练时长上限",
  completed_unknown: "已完成（具体原因未知）",
  provider_canceled: "Kaggle 已取消运行",
  provider_failed: "Kaggle 执行失败",
  user_canceled: "用户手动停止",
  training_failed: "训练失败",
  monitoring_timeout: "监控超时（结果未确认）",
  status_unavailable: "暂无法获取状态（未确认）",
  relay_failed: "Relay 处理失败，训练结果未确认",
};

const STOP_LEVELS = {
  training_stopped: "训练记录",
  early_stopping: "训练记录",
  epochs_completed: "训练记录",
  time_budget: "训练记录",
  training_failed: "训练记录",
  completed_unknown: "Kaggle 平台状态",
  provider_canceled: "Kaggle 平台状态",
  provider_failed: "Kaggle 平台状态",
  user_canceled: "用户操作",
  relay_failed: "Relay 处理结果",
  monitoring_timeout: "Relay 监控结果",
  status_unavailable: "Relay 监控结果",
};

const STOP_SOURCES = {
  training_log: "训练日志",
  provider: "Kaggle 平台",
  provider_status: "Kaggle 平台状态",
  relay: "Relay",
  relay_and_provider: "Relay 与 Kaggle",
};

const STOP_CONFIDENCE = {
  confirmed: "已确认",
  inferred: "推测（未确认）",
  suspected: "疑似（未确认）",
  unknown: "未知",
};

export function stopReasonLabel(reason) {
  return Object.hasOwn(STOP_REASON_LABELS, reason) ? STOP_REASON_LABELS[reason] : "停止原因未知";
}

export function describeStopDetails(job) {
  const details = stopDetails(job);
  if (!details) return null;

  const reason = details.reason;
  const trainingReason = details.training_reason;
  const headline = stopReasonLabel(reason);

  const notes = [];
  if (trainingReason) {
    notes.push(`训练阶段：${stopReasonLabel(trainingReason)}`);
  }
  if (details.suspected_reason) {
    notes.push(
      details.suspected_reason === "time_limit"
        ? "疑似达到 Kaggle 运行时限（推测，未确认）"
        : `疑似原因（推测，未确认）：${details.suspected_reason}`
    );
  }

  const explanations = [];
  if ([reason, trainingReason].includes("early_stopping")) {
    explanations.push(
      "连续多轮验证指标未改善触发正常早停；patience 仅控制等待轮数，不影响最佳权重保存，后续导出结果仍以实际产物为准。"
    );
  }
  if (reason === "provider_canceled") {
    explanations.push("平台取消状态本身无法确定具体取消原因。");
  }
  if (reason === "provider_failed") {
    explanations.push("平台执行失败不代表训练本身失败，训练可能已完成，请结合报错排查导出或后处理阶段。");
  }
  if (["monitoring_timeout", "status_unavailable"].includes(reason)) {
    explanations.push("此为 Relay 监控结果，不能据此判定训练已停止或失败。");
  }

  const diagnostics = [
    {
      label: "观测层级",
      value: Object.hasOwn(STOP_LEVELS, reason) ? STOP_LEVELS[reason] : "未知",
    },
    {
      label: "依据来源",
      value: Object.hasOwn(STOP_SOURCES, details.source)
        ? STOP_SOURCES[details.source]
        : typeof details.source === "string" && details.source
          ? details.source
          : "未提供",
    },
    {
      label: "确定程度",
      value: Object.hasOwn(STOP_CONFIDENCE, details.confidence)
        ? STOP_CONFIDENCE[details.confidence]
        : "未知",
    },
  ];

  if (details.provider_status) {
    diagnostics.push({ label: "Kaggle 状态", value: String(details.provider_status) });
  }
  if (details.message) {
    diagnostics.push({ label: "记录说明", value: String(details.message) });
  }

  for (const [key, label] of [
    ["epoch", "已回报轮次"],
    ["epochs", "设定总轮数"],
    ["best_epoch", "最佳轮次"],
    ["patience", "早停等待轮数"],
  ]) {
    if (Number.isSafeInteger(details[key]) && details[key] >= 0) {
      diagnostics.push({ label, value: String(details[key]) });
    }
  }

  if (
    typeof details.elapsed_seconds === "number" &&
    Number.isFinite(details.elapsed_seconds) &&
    details.elapsed_seconds >= 0
  ) {
    diagnostics.push({ label: "已用时间", value: fmtDuration(details.elapsed_seconds) });
  }

  return {
    headline,
    notes,
    explanations,
    diagnostics,
  };
}

export function generateRandomToken(length = 48) {
  const chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-";
  const bytes = new Uint8Array(length);
  crypto.getRandomValues(bytes);
  return Array.from(bytes, (value) => chars[value % chars.length]).join("");
}
