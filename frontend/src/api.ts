export interface Run {
  id: number;
  name: string;
  label?: string | null;
  output_xml_path: string;
  imported_at: string;
  comparisons: number;
  unresolved: number;
  failed: number;
}

export interface TestRow {
  test_id: number;
  suite: string;
  name: string;
  label?: string | null;
  test_status: string;
  comparison_id: number;
  keyword: string;
  status: string;
  degraded: number;
  review_state: string;
  thumbnail: string | null;
  rendering_only?: number;
  dom_verdict?: string | null;
  llm_decision?: string | null;
  baseline_event?: string | null;
}

/** Selectable for accept: an unresolved failure, or a rendering-only pass not yet accepted. */
export const acceptable = (row: TestRow) =>
  !row.degraded &&
  ((row.status === "FAIL" && row.review_state === "unresolved") ||
    (!!row.rendering_only && row.review_state !== "accepted"));

export const BASELINE_LABELS: Record<string, string> = {
  created: "New baseline",
  updated: "Updated baseline",
  missing: "Missing baseline",
};

export interface Region {
  x: number;
  y: number;
  width: number;
  height: number;
}

/** A page score is a difference: 1 − SSIM (0 = identical), or the worst
 *  block for block-based comparisons. Tiny values stay visible. */
export function formatScore(score: number | null | undefined): string {
  if (score == null) return "n/a";
  const value = Number(score);
  if (value === 0) return "0";
  if (Math.abs(value) < 1e-4) return value.toExponential(1);
  return String(Number(value.toPrecision(6)));
}

export const SCORE_HELP =
  "Difference between the pages: 1 − SSIM, 0 means identical. " +
  "Block-based comparisons report the worst block.";

const RENDERED_FORMATS = new Set(["pdf", "pcl5", "pclxl", "ps"]);
const RENDERED_EXTENSIONS = new Set(["pdf", "pcl", "pxl", "prn", "ps", "eps"]);

/** True for documents rasterized at a DPI (PDF, PCL, PostScript); false for
 *  images and screenshots. Results without `format` fall back to the extension. */
export function isRenderedDocument(descriptor: any): boolean {
  if (!descriptor) return false;
  if (descriptor.format) return RENDERED_FORMATS.has(String(descriptor.format));
  const path = String(descriptor.path ?? descriptor.url ?? "").split(/[?#]/)[0];
  const extension = path.includes(".") ? path.split(".").pop()!.toLowerCase() : "";
  return RENDERED_EXTENSIONS.has(extension);
}

/** Whether a comparison's documents have a meaningful rendering DPI. */
export function hasRenderedDocument(sidecar: any): boolean {
  return isRenderedDocument(sidecar?.reference) || isRenderedDocument(sidecar?.candidate);
}

/** Notes the result recorded for one page (not stored by the dashboard). */
export function pageNotes(sidecar: any, pageNo: number): string[] {
  const pages: any[] = Array.isArray(sidecar?.pages) ? sidecar.pages : [];
  const record = pages.find((p) => Number(p?.page) === pageNo);
  return Array.isArray(record?.notes) ? record.notes.map(String) : [];
}

export interface Page {
  id: number;
  page_no: number;
  status: string;
  score: number | null;
  threshold: number | null;
  review_state: string;
  regions: Region[];
  images: Record<string, string>;
}

export interface ComparisonDetail {
  id: number;
  keyword: string;
  test_name?: string;
  suite?: string;
  label?: string | null;
  status: string;
  degraded: number;
  review_state: string;
  reference_path: string | null;
  candidate_path: string | null;
  sidecar_json: any;
  images: string[];
  pages: Page[];
  rendering_only?: number;
  recompare_allowed?: boolean;
  recompare_refusal?: string | null;
}

export interface MaskEntry {
  page?: string | number;
  name?: string;
  type: string;
  [key: string]: any;
}

async function request(method: string, url: string, body?: any) {
  const response = await fetch(url, {
    method,
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  if (!response.ok) {
    let detail: any;
    try {
      detail = (await response.json()).detail;
    } catch {
      detail = response.statusText;
    }
    const error: any = new Error(
      typeof detail === "string" ? detail : detail?.message || JSON.stringify(detail),
    );
    error.status = response.status;
    error.detail = detail;
    throw error;
  }
  return response;
}

export interface RunsPage {
  runs: Run[];
  total: number;
}

export interface GridPage {
  rows: TestRow[];
  total: number;
}

export interface GroupMember {
  comparison_id: number;
  name: string;
  thumbnail: string | null;
}

export interface DiffGroup {
  group_key: string;
  count: number;
  thumbnail: string | null;
  members: GroupMember[];
}

export interface GroupsResponse {
  groups: DiffGroup[];
  ungrouped: number;
}

export interface BatchResult {
  accepted: { comparison_id: number }[];
  skipped: { comparison_id: number; reason: string }[];
}

export interface AcceptOptions {
  candidate_path?: string;
  reference_path?: string;
  check_reference?: boolean;
}

export const api = {
  runs: (limit = 100, offset = 0): Promise<RunsPage> =>
    request("GET", `/api/runs?limit=${limit}&offset=${offset}`).then((r) => r.json()),
  renameRun: (runId: number, label: string) =>
    request("PATCH", `/api/runs/${runId}`, { label }).then((r) => r.json()),
  deleteRun: (runId: number) =>
    request("DELETE", `/api/runs/${runId}`).then((r) => r.json()),
  tests: (runId: number, params = ""): Promise<GridPage> =>
    request("GET", `/api/runs/${runId}/tests${params}`).then((r) => r.json()),
  groups: (runId: number): Promise<GroupsResponse> =>
    request("GET", `/api/runs/${runId}/groups`).then((r) => r.json()),
  acceptRun: (runId: number, reason?: string): Promise<BatchResult> =>
    request("POST", `/api/runs/${runId}/accept`, { reason }).then((r) => r.json()),
  acceptBatch: (ids: number[], reason?: string): Promise<BatchResult> =>
    request("POST", "/api/comparisons/accept-batch", { ids, reason }).then((r) => r.json()),
  comparison: (id: number): Promise<ComparisonDetail> =>
    request("GET", `/api/comparisons/${id}`).then((r) => r.json()),
  ingest: (outputXml: string) =>
    request("POST", "/api/ingest", { output_xml: outputXml }).then((r) => r.json()),
  acceptComparison: (id: number, reason?: string, options?: AcceptOptions) =>
    request("POST", `/api/comparisons/${id}/accept`, { reason, ...options }).then((r) => r.json()),
  acceptPage: (id: number, reason?: string, options?: AcceptOptions) =>
    request("POST", `/api/pages/${id}/accept`, { reason, ...options }).then((r) => r.json()),
  rejectComparison: (id: number, reason?: string) =>
    request("POST", `/api/comparisons/${id}/reject`, { reason }).then((r) => r.json()),
  getMasks: (file: string): Promise<{ file: string; masks: MaskEntry[] }> =>
    request("GET", `/api/masks?file=${encodeURIComponent(file)}`).then((r) => r.json()),
  putMasks: (file: string, masks: MaskEntry[] | string) =>
    request("PUT", "/api/masks", { file, masks }).then((r) => r.json()),
  maskPreview: (body: any) =>
    request("POST", "/api/mask-preview", body).then((r) => r.json()),
  recompare: (comparisonId: number, masks: any, settings?: any) =>
    request("POST", "/api/recompare", { comparison_id: comparisonId, masks, settings }).then((r) =>
      r.json(),
    ),
  regionText: (comparisonId: number, pageNo: number, region: Region) =>
    request("POST", `/api/comparisons/${comparisonId}/region-text`, {
      page_no: pageNo,
      region,
    }).then((r) => r.json()),
  history: (comparisonId: number) =>
    request("GET", `/api/comparisons/${comparisonId}/history`).then((r) => r.json()),
  flaky: () => request("GET", "/api/flaky").then((r) => r.json()),
  capabilities: () => request("GET", "/api/capabilities").then((r) => r.json()),
};

export const assetUrl = (token: string) => `/api/assets/${encodeURIComponent(token)}`;
