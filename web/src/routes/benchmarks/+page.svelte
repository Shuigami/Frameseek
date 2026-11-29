<script lang="ts">
	import { benchmarks, type Benchmarks } from '#lib/api.ts';

	let data = $state<Benchmarks | null>(null);
	let error = $state('');

	$effect(() => {
		benchmarks()
			.then((b) => (data = b))
			.catch(() => (error = 'Evaluation results are not available right now.'));
	});

	// ordre de lecture : ce que chaque brique apporte seule, puis la fusion et ses réglages
	const ORDER = [
		'image',
		'image_clip',
		'image_1kf',
		'dialogue_dense',
		'dialogue_hybrid',
		'hybrid',
		'hybrid_no_threshold',
		'hybrid_dense_060',
		'hybrid_dense_070'
	];
	const DEFAULT = 'hybrid';
	const TYPES: [string, string][] = [
		['visual', 'Visual'],
		['dialogue', 'Dialogue'],
		['mixed', 'Mixed']
	];

	const rows = $derived(
		data ? ORDER.filter((k) => data!.configs[k]).map((k) => ({ key: k, ...data!.configs[k] })) : []
	);
	const prod = $derived(data?.production);
	const prodRows = $derived(
		prod ? ORDER.filter((k) => prod.configs[k]).map((k) => ({ key: k, ...prod.configs[k] })) : []
	);
	const pc = (x: number) => `${Math.round(x * 100)}%`;
	const ms = (x?: number) => (x === undefined ? '—' : `${Math.round(x)} ms`);
	const best = (metric: 'recall@1' | 'recall@5' | 'recall@10' | 'mrr') =>
		Math.max(...rows.map((r) => r.metrics[metric]));
</script>

<svelte:head>
	<title>Benchmarks — Frameseek</title>
</svelte:head>

<main class="mx-auto max-w-[1240px] px-5 pt-10 pb-16 sm:px-8 sm:pt-12">
	<header class="max-w-3xl">
		<h1 class="text-[clamp(2.75rem,7vw,5rem)] leading-[0.85] font-extrabold [font-stretch:62%]">
			Benchmarks
		</h1>
		<p class="mt-5 max-w-[62ch] text-lg leading-relaxed text-muted">
			Each search variant replays the same annotated queries. A query is a hit at rank <i>k</i>
			if one of the first <i>k</i> scenes is in the right film and overlaps
			the expected moment.
		</p>
	</header>

	{#if error}
		<p class="mt-12 text-dialogue">{error}</p>
	{:else if data}
		<p class="mt-8 text-sm text-muted">
			{data.queries} queries, measured on {new Date(data.date).toLocaleDateString('en-GB')} on {data.hardware}.
		</p>

		<div class="mt-4 overflow-x-auto">
			<table class="w-full min-w-[720px] border-collapse text-left">
				<caption class="sr-only">Results by search variant</caption>
				<thead class="text-sm text-muted">
					<tr class="border-b border-ink">
						<th scope="col" class="py-2 pr-4 font-medium">Variant</th>
						<th scope="col" class="px-3 py-2 text-right font-medium">Recall@1</th>
						<th scope="col" class="px-3 py-2 text-right font-medium">Recall@5</th>
						<th scope="col" class="px-3 py-2 text-right font-medium">Recall@10</th>
						<th scope="col" class="px-3 py-2 text-right font-medium">MRR</th>
						<th scope="col" class="px-3 py-2 text-right font-medium">p50 latency</th>
						<th scope="col" class="py-2 pl-3 text-right font-medium">p95</th>
					</tr>
				</thead>
				<tbody>
					{#each rows as r (r.key)}
						{@const m = r.metrics}
						<tr class="border-b border-rule" class:bg-sheet={r.key === DEFAULT}>
							<th scope="row" class="py-3 pr-4 font-normal" class:font-semibold={r.key === DEFAULT}>
								{r.label}
							</th>
							{#each ['recall@1', 'recall@5', 'recall@10'] as const as k (k)}
								<td class="px-3 py-3 text-right" class:font-semibold={m[k] === best(k)}>{pc(m[k])}</td>
							{/each}
							<td class="px-3 py-3 text-right" class:font-semibold={m.mrr === best('mrr')}
								>{m.mrr.toFixed(3)}</td
							>
							<td class="px-3 py-3 text-right text-muted">{ms(m.latency_p50_ms)}</td>
							<td class="py-3 pl-3 text-right text-muted">{ms(m.latency_p95_ms)}</td>
						</tr>
					{/each}
				</tbody>
			</table>
		</div>
		<p class="mt-3 text-sm text-muted">
			Bold: the best score in each column. Highlighted: the variant this site serves. Latency
			includes encoding the query and searching; CLIP is searched in memory, so its latency is not
			comparable.
		</p>

		{#if prod}
			<h2 class="mt-16 text-2xl font-bold [font-stretch:75%]">In production</h2>
			<p class="mt-3 max-w-[62ch] text-muted">
				The same {prod.queries} queries, replayed on the server hosting this site ({prod.hardware}) on
				{new Date(prod.date).toLocaleDateString('en-GB')}. Quality does not change; the latency is
				what you get when you search here.
			</p>
			<div class="mt-4 overflow-x-auto">
				<table class="w-full min-w-[640px] border-collapse text-left">
					<caption class="sr-only">Results measured on the production server</caption>
					<thead class="text-sm text-muted">
						<tr class="border-b border-ink">
							<th scope="col" class="py-2 pr-4 font-medium">Variant</th>
							<th scope="col" class="px-3 py-2 text-right font-medium">Recall@5</th>
							<th scope="col" class="px-3 py-2 text-right font-medium">MRR</th>
							<th scope="col" class="px-3 py-2 text-right font-medium">p50 latency</th>
							<th scope="col" class="px-3 py-2 text-right font-medium">p95</th>
							<th scope="col" class="py-2 pl-3 text-right font-medium">p50 on GPU</th>
						</tr>
					</thead>
					<tbody>
						{#each prodRows as r (r.key)}
							{@const m = r.metrics}
							<tr class="border-b border-rule" class:bg-sheet={r.key === DEFAULT}>
								<th scope="row" class="py-3 pr-4 font-normal" class:font-semibold={r.key === DEFAULT}>
									{r.label}
								</th>
								<td class="px-3 py-3 text-right">{pc(m['recall@5'])}</td>
								<td class="px-3 py-3 text-right">{m.mrr.toFixed(3)}</td>
								<td class="px-3 py-3 text-right">{ms(m.latency_p50_ms)}</td>
								<td class="px-3 py-3 text-right">{ms(m.latency_p95_ms)}</td>
								<td class="py-3 pl-3 text-right text-muted"
									>{ms(data.configs[r.key]?.metrics.latency_p50_ms)}</td
								>
							</tr>
						{/each}
					</tbody>
				</table>
			</div>
		{/if}

		<h2 class="mt-16 text-2xl font-bold [font-stretch:75%]">Recall@5 by query type</h2>
		<div class="mt-4 overflow-x-auto">
			<table class="w-full min-w-[640px] border-collapse text-left">
				<caption class="sr-only">Recall@5 by query type and language</caption>
				<thead class="text-sm text-muted">
					<tr class="border-b border-ink">
						<th scope="col" class="py-2 pr-4 font-medium">Variant</th>
						{#each TYPES as [k, label] (k)}
							<th scope="col" class="px-3 py-2 text-right font-medium"
								>{label} <span class="font-normal">({rows[0]?.by_type[k]?.n})</span></th
							>
						{/each}
						<th scope="col" class="px-3 py-2 text-right font-medium"
							>English <span class="font-normal">({rows[0]?.by_lang.en?.n})</span></th
						>
						<th scope="col" class="py-2 pl-3 text-right font-medium"
							>French <span class="font-normal">({rows[0]?.by_lang.fr?.n})</span></th
						>
					</tr>
				</thead>
				<tbody>
					{#each rows as r (r.key)}
						<tr class="border-b border-rule" class:bg-sheet={r.key === DEFAULT}>
							<th scope="row" class="py-3 pr-4 font-normal" class:font-semibold={r.key === DEFAULT}>
								{r.label}
							</th>
							{#each TYPES as [k] (k)}
								<td class="px-3 py-3 text-right">{pc(r.by_type[k]['recall@5'])}</td>
							{/each}
							<td class="px-3 py-3 text-right">{pc(r.by_lang.en['recall@5'])}</td>
							<td class="py-3 pl-3 text-right">{pc(r.by_lang.fr['recall@5'])}</td>
						</tr>
					{/each}
				</tbody>
			</table>
		</div>

		<section class="mt-16 max-w-[68ch] leading-relaxed">
			<h2 class="text-2xl font-bold [font-stretch:75%]">Method</h2>
			<p class="mt-3 text-muted">
				The queries were written from contact sheets of the shots and from the transcripts:
				descriptions of what is on screen, lines paraphrased the way you remember them, and mixed
				queries that combine both. Describing keyframes slightly favours image search. A third of
				the queries are in French, while all the dialogue is in English. Each query gives one or
				more expected time ranges. The dialogue thresholds were tuned on this same query set, so the
				default variant's numbers are slightly optimistic.
			</p>
		</section>
	{:else}
		<p class="mt-12 text-sm text-muted">Loading…</p>
	{/if}
</main>
