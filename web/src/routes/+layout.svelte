<script lang="ts">
	import '../app.css';
	import favicon from '#lib/assets/favicon.svg';
	import { page } from '$app/state';
	import type { LayoutProps } from './$types';

	let { children }: LayoutProps = $props();

	const links = [
		{ href: '/', label: 'Recherche' },
		{ href: '/benchmarks/', label: 'Benchmarks' }
	];
</script>

<svelte:head>
	<link rel="icon" href={favicon} />
	<title>Frameseek — recherche de scènes dans les films</title>
	<meta
		name="description"
		content="Décrivez un moment de film : Frameseek retrouve le plan exact, dans l'image comme dans les dialogues."
	/>
</svelte:head>

<nav
	class="mx-auto flex max-w-[1240px] justify-end gap-6 px-5 pt-5 text-sm sm:px-8"
	aria-label="Pages"
>
	{#each links as l (l.href)}
		<a
			href={l.href}
			aria-current={page.url.pathname === l.href ? 'page' : undefined}
			class="text-muted underline-offset-4 hover:text-ink aria-[current=page]:text-ink aria-[current=page]:underline"
			>{l.label}</a
		>
	{/each}
</nav>

{@render children()}
