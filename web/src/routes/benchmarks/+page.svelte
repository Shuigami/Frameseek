<script lang="ts">
	import { benchmarks, type Benchmarks } from '#lib/api.ts';

	let data = $state<Benchmarks | null>(null);
	let error = $state('');

	$effect(() => {
		benchmarks()
			.then((b) => (data = b))
			.catch(() => (error = 'Les résultats de l’évaluation ne sont pas disponibles pour le moment.'));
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
		['visual', 'Visuelles'],
		['dialogue', 'Dialogue'],
		['mixed', 'Mixtes']
	];

	const rows = $derived(
		data ? ORDER.filter((k) => data!.configs[k]).map((k) => ({ key: k, ...data!.configs[k] })) : []
	);
	const prod = $derived(data?.production);
	const prodRows = $derived(
		prod ? ORDER.filter((k) => prod.configs[k]).map((k) => ({ key: k, ...prod.configs[k] })) : []
	);
	const pc = (x: number) => `${Math.round(x * 100)} %`;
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
			Chaque variante de la recherche rejoue les mêmes requêtes annotées. Une requête est
			réussie au rang <i>k</i> si l’une des <i>k</i> premières scènes est dans le bon film et chevauche
			le moment attendu.
		</p>
	</header>

	{#if error}
		<p class="mt-12 text-dialogue">{error}</p>
	{:else if data}
		<p class="mt-8 text-sm text-muted">
			{data.queries} requêtes, mesuré le {new Date(data.date).toLocaleDateString('fr-FR')} sur {data.hardware}.
		</p>

		<div class="mt-4 overflow-x-auto">
			<table class="w-full min-w-[720px] border-collapse text-left">
				<caption class="sr-only">Résultats par variante de la recherche</caption>
				<thead class="text-sm text-muted">
					<tr class="border-b border-ink">
						<th scope="col" class="py-2 pr-4 font-medium">Variante</th>
						<th scope="col" class="px-3 py-2 text-right font-medium">Recall@1</th>
						<th scope="col" class="px-3 py-2 text-right font-medium">Recall@5</th>
						<th scope="col" class="px-3 py-2 text-right font-medium">Recall@10</th>
						<th scope="col" class="px-3 py-2 text-right font-medium">MRR</th>
						<th scope="col" class="px-3 py-2 text-right font-medium">Latence p50</th>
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
			En gras : le meilleur score de chaque colonne. Sur fond clair : la variante servie par le
			site. La latence inclut l’encodage de la requête et la recherche ; CLIP est cherché en mémoire,
			sa latence ne se compare pas aux autres.
		</p>

		{#if prod}
			<h2 class="mt-16 text-2xl font-bold [font-stretch:75%]">En production</h2>
			<p class="mt-3 max-w-[62ch] text-muted">
				Les mêmes {prod.queries} requêtes, rejouées sur le serveur qui héberge ce site : {prod.hardware},
				le {new Date(prod.date).toLocaleDateString('fr-FR')}. La qualité ne bouge pas ; la latence
				est celle que vous obtenez en cherchant ici.
			</p>
			<div class="mt-4 overflow-x-auto">
				<table class="w-full min-w-[640px] border-collapse text-left">
					<caption class="sr-only">Résultats mesurés sur le serveur de production</caption>
					<thead class="text-sm text-muted">
						<tr class="border-b border-ink">
							<th scope="col" class="py-2 pr-4 font-medium">Variante</th>
							<th scope="col" class="px-3 py-2 text-right font-medium">Recall@5</th>
							<th scope="col" class="px-3 py-2 text-right font-medium">MRR</th>
							<th scope="col" class="px-3 py-2 text-right font-medium">Latence p50</th>
							<th scope="col" class="px-3 py-2 text-right font-medium">p95</th>
							<th scope="col" class="py-2 pl-3 text-right font-medium">p50 sur GPU</th>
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

		<h2 class="mt-16 text-2xl font-bold [font-stretch:75%]">Recall@5 par type de requête</h2>
		<div class="mt-4 overflow-x-auto">
			<table class="w-full min-w-[640px] border-collapse text-left">
				<caption class="sr-only">Recall@5 par type et par langue de requête</caption>
				<thead class="text-sm text-muted">
					<tr class="border-b border-ink">
						<th scope="col" class="py-2 pr-4 font-medium">Variante</th>
						{#each TYPES as [k, label] (k)}
							<th scope="col" class="px-3 py-2 text-right font-medium"
								>{label} <span class="font-normal">({rows[0]?.by_type[k]?.n})</span></th
							>
						{/each}
						<th scope="col" class="px-3 py-2 text-right font-medium"
							>Anglais <span class="font-normal">({rows[0]?.by_lang.en?.n})</span></th
						>
						<th scope="col" class="py-2 pl-3 text-right font-medium"
							>Français <span class="font-normal">({rows[0]?.by_lang.fr?.n})</span></th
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
			<h2 class="text-2xl font-bold [font-stretch:75%]">Méthode</h2>
			<p class="mt-3 text-muted">
				Les requêtes sont écrites à partir de planches-contact des plans et des transcriptions :
				des descriptions de ce qu’on voit, des répliques reformulées comme on s’en souvient, et
				des requêtes mixtes qui combinent les deux. Décrire les images clés favorise un peu la
				recherche par l’image. Un tiers est en français alors que tous les dialogues sont en anglais. Chaque
				requête donne un ou plusieurs intervalles de temps attendus. Les seuils des dialogues ont
				été choisis sur ce même jeu de requêtes : les chiffres de la variante par défaut sont donc
				un peu optimistes.
			</p>
		</section>
	{:else}
		<p class="mt-12 text-sm text-muted">Chargement…</p>
	{/if}
</main>
