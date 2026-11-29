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

async function get<T>(url: string, signal?: AbortSignal): Promise<T> {
	const r = await fetch(url, { signal });
	if (!r.ok) throw new Error(`HTTP ${r.status}`);
	return r.json();
}

export const search = (q: string, film: string, signal?: AbortSignal) =>
	get<SearchResult>(
		`/api/search?${new URLSearchParams({ q, ...(film ? { film } : {}) })}`,
		signal
	);

export const films = () => get<Film[]>('/api/films');

/** 75.4 → « 01:15 » ; au-delà d'une heure, « 1:01:15 ». */
export function tc(sec: number): string {
	const s = Math.floor(sec);
	const mm = String(Math.floor((s % 3600) / 60)).padStart(2, '0');
	const ss = String(s % 60).padStart(2, '0');
	return s >= 3600 ? `${Math.floor(s / 3600)}:${mm}:${ss}` : `${mm}:${ss}`;
}
