export type Scene = {
	film_id: string;
	title: string;
	duration: number;
	t_start: number;
	t_end: number;
	t_play: number;
	score: number;
	sources: ('image' | 'dialogue')[];
	dialogue: { t_start: number; t_end: number; text: string } | null;
	thumb_url: string | null;
	video_url: string;
};

export type SearchResult = { query: string; took_ms: number; scenes: Scene[] };

export type Film = {
	id: string;
	title: string;
	year: number | null;
	license: string;
	source: string;
	duration: number;
};

export type Metrics = {
	'recall@1': number;
	'recall@5': number;
	'recall@10': number;
	mrr: number;
	n: number;
	latency_p50_ms?: number;
	latency_p95_ms?: number;
};

export type Benchmarks = {
	date: string;
	queries: number;
	hardware: string;
	configs: Record<
		string,
		{
			label: string;
			metrics: Metrics;
			by_type: Record<string, Metrics>;
			by_lang: Record<string, Metrics>;
		}
	>;
	// la même évaluation rejouée sur le VPS, absente en local
	production?: Omit<Benchmarks, 'production'>;
};

async function get<T>(url: string, signal?: AbortSignal): Promise<T> {
	const r = await fetch(url, { signal });
	// 429 : limite de recherches par minute, le message de l'API s'affiche tel quel
	if (r.status === 429) throw new Error((await r.json()).detail, { cause: 429 });
	if (!r.ok) throw new Error(`HTTP ${r.status}`);
	return r.json();
}

export const search = (q: string, film: string, signal?: AbortSignal) =>
	get<SearchResult>(
		`/api/search?${new URLSearchParams({ q, ...(film ? { film } : {}) })}`,
		signal
	);

export const films = () => get<Film[]>('/api/films');

export const benchmarks = () => get<Benchmarks>('/api/metrics');

/** 75.4 → « 01:15 » ; au-delà d'une heure, « 1:01:15 ». */
export function tc(sec: number): string {
	const s = Math.floor(sec);
	const mm = String(Math.floor((s % 3600) / 60)).padStart(2, '0');
	const ss = String(s % 60).padStart(2, '0');
	return s >= 3600 ? `${Math.floor(s / 3600)}:${mm}:${ss}` : `${mm}:${ss}`;
}
