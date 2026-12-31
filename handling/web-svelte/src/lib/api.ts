export type Phase = 'ready' | 'encoding_image' | 'prefilling' | 'generating';

export interface RequestStat {
	id: string;
	time: string;
	endpoint: string;
	prompt_tok: number;
	cached_tok: number;
	gen_tok: number;
	decode_tps: number;
	prefill_tps: number;
	prefill_s: number;
	duration_s: number;
	finish_reason: string;
	cache_mode: string;
}

export interface Metrics {
	version?: string;
	commit?: string;
	state: Phase;
	model: string;
	device: string;
	gpu_arch: string;
	port: number;
	ctx_max: number;
	uptime_s: number;
	active_req_id: string;
	queued: number;
	live: {
		decode_tps: number;
		gen_tokens: number;
		gen_s: number;
		prefill_done: number;
		prefill_total: number;
		prefill_s: number;
		prefill_tps: number;
	};
	last: { decode_tps: number; prefill_tps: number } | null;
	best: { decode_tps: number; prefill_tps: number };
	totals: { requests: number; cache_hit_pct: number };
	decode_hist: number[];
	prefill_hist: number[];
	requests: RequestStat[];
	logs: string[];
	tiers: {
		n_managed: number;
		vram_slots: number;
		ram_slots: number;
		ssd_slots: number;
		vram_hits: number;
		ram_hits: number;
		misses: number;
		ram_arena_gb: number;
		vram_dense_gb: number;
		vram_slab_gb: number;
		kv_gb: number;
		vram_free_gb: number;
		vram_total_gb: number;
		cpu_threads: number;
		cpu_kernel: string;
	};
	strata: {
		layers: number;
		cols: number;
		per_cell: number;
		per_layer: number;
		vram: number[] | number[][];
		ram: number[] | number[][];
		heat: number[] | number[][];
	};
	cache: {
		live_tokens: number;
		max_ctx: number;
		ctx_used_pct?: number;
		last_mode: string;
		last_miss_reason?: string;
		trie_nodes: number;
		disk_entries: number;
		disk_used_mb: number;
		disk_max_gb: number;
		disk_used_pct?: number;
		disk_hits: number;
		checkpoints: { pos: number; hits: number; label: string; mb: number }[];
	};
	vision: {
		enabled: boolean;
		kernel: string;
		threads: number;
		layers: number;
		live_layer: number;
		cache_entries: number;
		encoded_total: number;
		last_ms: number;
	};
	guardrails: {
		ram_limit_gib: number;
		ram_hard_gib: number;
		ram_soft_gib: number;
		ram_avail_gib: number;
		vram_hard_mb: number;
		vram_soft_mb: number;
		cpu_hard_pct: number;
		cpu_soft_pct: number;
		phys_cores_used: number;
		phys_cores_total: number;
	};
}

export const fmt = (v: number, decimals = 0) =>
	Number.isFinite(v)
		? v.toLocaleString('en-US', { minimumFractionDigits: decimals, maximumFractionDigits: decimals })
		: '—';
export const pct = (value: number, total: number) =>
	total > 0 ? Math.max(0, Math.min(100, (value / total) * 100)) : 0;
export const pad = (value: number) => String(Math.floor(value)).padStart(2, '0');
export const elapsed = (s: number) => [s / 3600, (s / 60) % 60, s % 60].map(pad).join(':');
export function modeColor(mode: string) {
	if (mode?.startsWith('nvme')) return 'amber';
	if (mode?.startsWith('radix')) return 'sky';
	if (mode === 'cold-reset') return 'rose';
	return 'mint';
}

export function errorText(error: unknown) {
	return error instanceof Error ? error.message : 'Request failed. Please try again.';
}

const API_KEY_STORAGE = 'nimblechonk.api_key';

function storedApiKey() {
	if (typeof window === 'undefined') return '';
	try {
		return window.sessionStorage.getItem(API_KEY_STORAGE) ?? '';
	} catch {
		return '';
	}
}

function rememberApiKey(key: string) {
	if (typeof window === 'undefined') return;
	try {
		window.sessionStorage.setItem(API_KEY_STORAGE, key);
	} catch {
		// The retry below still uses the key when browser storage is unavailable.
	}
}

export async function request(path: string, body?: unknown, signal?: AbortSignal) {
	const send = (key: string) =>
		fetch(path, {
			signal,
			cache: 'no-store',
			method: body === undefined ? 'GET' : 'POST',
			headers: {
				...(body === undefined ? {} : { 'Content-Type': 'application/json' }),
				...(key ? { Authorization: `Bearer ${key}` } : {})
			},
			...(body === undefined ? {} : { body: JSON.stringify(body) })
		});
	let response = await send(storedApiKey());
	if (response.status === 401 && typeof window !== 'undefined') {
		const key = window.prompt('NimbleChonk API key (saved for this tab):')?.trim();
		if (key) {
			rememberApiKey(key);
			response = await send(key);
		}
	}
	if (!response.ok || response.headers.get('Content-Type')?.includes('text/html')) {
		const data = await response.json().catch(() => null);
		throw new Error(
			data?.error?.message ||
				data?.error ||
				data?.note ||
				data?.message ||
				`NimbleChonk API unavailable (${response.status}). Check the local server.`
		);
	}
	return response;
}

export async function json<T>(
	path: string,
	body?: unknown,
	signal = AbortSignal.timeout(15000)
): Promise<T> {
	const result = await (await request(path, body, signal)).json();
	if (result?.ok === false || result?.error)
		throw new Error(result.note || result.error?.message || result.error || 'Request failed');
	return result;
}
