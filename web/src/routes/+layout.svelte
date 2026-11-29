<script lang="ts">
	import '../app.css';
	import favicon from '#lib/assets/favicon.svg';
	import type { LayoutProps } from './$types';

	let { children }: LayoutProps = $props();
</script>

<svelte:head>
	<link rel="icon" href={favicon} />
	<title>Frameseek — recherche de scènes dans les films</title>
	<meta
		name="description"
		content="Décrivez un moment de film : Frameseek retrouve le plan exact, dans l'image comme dans les dialogues."
	/>
</svelte:head>

{@render children()}
