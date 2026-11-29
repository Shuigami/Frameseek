<script lang="ts">
	import { browser } from '$app/env';
	import { goto } from '$app/navigation';
	import { page } from '$app/state';
	import { films as loadFilms, search, tc, type Film, type Scene, type SearchResult } from '#lib/api.ts';

	// des requêtes qui montrent les deux moteurs : ce qu'on voit, ce qu'on entend, un nom propre,
	// et une en français (les requêtes sont multilingues)
	const EXAMPLES = [
		'a llama on a mountain',
		'mushrooms in a dark forest',
		'a giant robot in a city street',
		'someone asks a stranger if he has a moment',
		'he is scared of the robotic hand',
		'un dragon dans la neige',
		'Gatekeepers'
	];

	let filmList = $state<Film[]>([]);
	let input = $state('');
	let film = $state('');
	let result = $state<SearchResult | null>(null);
	let loading = $state(false);
	let error = $state('');
	let playing = $state<Scene | null>(null);
	let dialog: HTMLDialogElement;

	// l'URL porte la recherche : un lien partagé rejoue la même requête
	const q = $derived(browser ? (page.url.searchParams.get('q') ?? '') : '');
	const filmParam = $derived(browser ? (page.url.searchParams.get('film') ?? '') : '');

	$effect(() => {
		loadFilms()
			.then((f) => (filmList = f))
			.catch(() => {});
	});

	$effect(() => {
		const query = q;
		const f = filmParam;
		input = query;
		film = f;
		if (!query) {
			result = null;
			error = '';
			return;
		}
		const ctrl = new AbortController();
		loading = true;
		error = '';
		search(query, f, ctrl.signal)
			.then((r) => (result = r))
			.catch((e) => {
				if (e.name === 'AbortError') return;
				error =
					e.cause === 429
						? e.message
						: 'The search engine is not responding. Try again in a moment.';
			})
			.finally(() => {
				if (!ctrl.signal.aborted) loading = false;
			});
		return () => ctrl.abort();
	});

	function run(query: string) {
		const params = new URLSearchParams();
		if (query.trim()) params.set('q', query.trim());
		if (film) params.set('film', film);
		goto(`?${params}`, { reset: false });
	}

	function open(scene: Scene) {
		playing = scene;
		dialog.showModal();
	}

	const pct = (t: number, d: number) => (100 * t) / d;

	// les autres scènes trouvées dans le même film, en repère discret sur la bande
	const byFilm = $derived(
		Map.groupBy(result?.scenes ?? [], (s) => s.film_id) as Map<string, Scene[]>
	);
</script>

<main class="mx-auto max-w-[1240px] px-5 pt-10 pb-16 sm:px-8 sm:pt-16">
	<header class="max-w-3xl">
		<h1
			class="text-[clamp(3.5rem,11vw,7.5rem)] leading-[0.82] font-extrabold tracking-[-0.02em] [font-stretch:62%]"
		>
			Frameseek
		</h1>
		<p class="mt-5 max-w-[54ch] text-lg leading-relaxed text-muted">
			Describe a moment from a film. Frameseek finds the exact shot, from what you see or what is
			said, and plays it from there.
		</p>
	</header>

	<form
		class="mt-8 flex max-w-4xl flex-wrap gap-2"
		onsubmit={(e) => {
			e.preventDefault();
			run(input);
		}}
	>
		<label for="q" class="sr-only">Describe a scene or a line of dialogue</label>
		<input
			id="q"
			type="search"
			bind:value={input}
			maxlength="200"
			autocomplete="off"
			placeholder="a scene, a line, a name…"
			class="h-14 min-w-[16rem] flex-1 rounded-md border border-rule bg-sheet px-4 text-lg placeholder:text-muted/70 focus:border-ink focus:outline-none"
		/>
		<label for="film" class="sr-only">Limit to one film</label>
		<select
			id="film"
			bind:value={film}
			onchange={() => input.trim() && run(input)}
			class="h-14 rounded-md border border-rule bg-sheet px-3 text-base"
		>
			<option value="">All films</option>
			{#each filmList as f (f.id)}
				<option value={f.id}>{f.title}</option>
			{/each}
		</select>
		<button
			class="h-14 rounded-md bg-ink px-7 text-base font-semibold text-sheet hover:bg-ink/85"
			>Search</button
		>
	</form>

	<div class="mt-4 flex max-w-4xl flex-wrap items-center gap-2">
		<span class="mr-1 text-sm text-muted">Try</span>
		{#each EXAMPLES as ex (ex)}
			<button
				type="button"
				onclick={() => run(ex)}
				class="rounded-full border border-rule px-3 py-1 text-sm hover:border-ink"
				aria-pressed={q === ex}
				class:bg-ink={q === ex}
				class:text-sheet={q === ex}>{ex}</button
			>
		{/each}
	</div>

	<section class="mt-14" aria-live="polite" aria-busy={loading}>
		{#if error}
			<p class="text-dialogue">{error}</p>
		{:else if loading && !result}
			<p class="text-sm text-muted">Searching…</p>
		{:else if result}
			<p class="mb-5 text-sm text-muted">
				{#if loading}
					Searching…
				{:else if result.scenes.length}
					{result.scenes.length} scenes for “{result.query}”, in {result.took_ms} ms
				{/if}
			</p>
			{#if !result.scenes.length}
				<p class="max-w-[60ch]">
					No scenes for “{result.query}”. Describe what is on screen, or quote a line of
					dialogue.
				</p>
			{:else}
				<ol
					class="grid gap-x-6 gap-y-10 transition-opacity sm:grid-cols-2 lg:grid-cols-3"
					class:opacity-50={loading}
				>
					{#each result.scenes as s (s.film_id + s.t_start)}
						<li>
							<button
								type="button"
								onclick={() => open(s)}
								class="group relative block aspect-video w-full overflow-hidden rounded-sm bg-ink"
								aria-label="Play {s.title} at {tc(s.t_play)}"
							>
								{#if s.thumb_url}
									<img
										src={s.thumb_url}
										alt=""
										loading="lazy"
										class="size-full object-contain transition-transform duration-300 group-hover:scale-[1.02]"
									/>
								{/if}
								<span
									class="absolute bottom-2 left-2 rounded-sm bg-ink/85 px-1.5 py-0.5 text-xs text-sheet"
									>{tc(s.t_play)}</span
								>
							</button>

							<div class="mt-3 flex items-baseline justify-between gap-3">
								<h2 class="text-lg leading-tight font-semibold [font-stretch:82%]">{s.title}</h2>
								<span class="shrink-0 text-sm text-muted">{tc(s.t_start)}–{tc(s.t_end)}</span>
							</div>

							<div
								class="relative mt-2 h-1.5 rounded-full bg-rule"
								role="img"
								aria-label="Position in the film: {tc(s.t_start)} to {tc(s.t_end)} of {tc(
									s.duration
								)}"
							>
								{#each byFilm.get(s.film_id) ?? [] as other (other.t_start)}
									{#if other !== s}
										<span
											class="absolute inset-y-0 rounded-full bg-muted/35"
											style:left="{pct(other.t_start, s.duration)}%"
											style:width="max(3px, {pct(other.t_end - other.t_start, s.duration)}%)"
										></span>
									{/if}
								{/each}
								<span
									class="absolute -inset-y-px rounded-full bg-ink"
									style:left="{pct(s.t_start, s.duration)}%"
									style:width="max(4px, {pct(s.t_end - s.t_start, s.duration)}%)"
								></span>
							</div>

							<p class="mt-3 flex gap-1.5 text-xs font-medium">
								{#each s.sources as src (src)}
									<span
										class="rounded-full px-2 py-0.5 text-sheet"
										class:bg-image={src === 'image'}
										class:bg-dialogue={src === 'dialogue'}
										>{src === 'image' ? 'Image' : 'Dialogue'}</span
									>
								{/each}
							</p>

							{#if s.dialogue}
								<blockquote
									class="mt-2 line-clamp-3 border-l-2 border-dialogue pl-3 text-sm leading-snug text-muted"
								>
									“{s.dialogue.text}”
								</blockquote>
							{/if}
						</li>
					{/each}
				</ol>
			{/if}
		{/if}
	</section>

	<footer class="mt-24 border-t border-rule pt-6 text-sm text-muted">
		<p>
			Demo corpus: open short films from the Blender Foundation, under Creative Commons
			licenses.
		</p>
		<ul class="mt-2 flex flex-wrap gap-x-5 gap-y-1">
			{#each filmList as f (f.id)}
				<li>
					<a href={f.source} class="underline decoration-rule underline-offset-2 hover:text-ink"
						>{f.title}</a
					>
					({f.year}), {f.license}
				</li>
			{/each}
		</ul>
	</footer>
</main>

<dialog
	bind:this={dialog}
	onclose={() => (playing = null)}
	onclick={(e) => e.target === dialog && dialog.close()}
	class="m-auto w-[min(1100px,94vw)] overflow-hidden rounded-md bg-ink p-0 text-sheet backdrop:bg-ink/75"
	aria-label={playing ? `${playing.title}, at ${tc(playing.t_play)}` : 'Player'}
>
	{#if playing}
		{@const p = playing}
		<!-- svelte-ignore a11y_media_has_caption -->
		<video
			src={p.video_url}
			controls
			autoplay
			playsinline
			class="aspect-video w-full bg-black"
			onloadedmetadata={(e) => (e.currentTarget.currentTime = p.t_play)}
		></video>
		<div class="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-2 px-5 py-4">
			<p>
				<span class="text-lg font-semibold [font-stretch:82%]">{p.title}</span>
				<span class="ml-2 text-sheet/70">{tc(p.t_start)}–{tc(p.t_end)}</span>
			</p>
			<form method="dialog">
				<button class="rounded-md border border-sheet/30 px-4 py-1.5 text-sm hover:border-sheet"
					>Close</button
				>
			</form>
		</div>
		{#if p.dialogue}
			<p class="max-w-[70ch] px-5 pb-5 text-sheet/80">“{p.dialogue.text}”</p>
		{/if}
	{/if}
</dialog>
