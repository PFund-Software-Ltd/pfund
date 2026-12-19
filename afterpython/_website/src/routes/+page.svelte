<script lang="ts">
	import type { PageProps } from './$types';
	import MarkdownRenderer from '#lib/components/MarkdownRenderer.svelte';
	import Announcement from '#lib/components/Announcement.svelte';
	import StarIcon from '#lib/components/StarIcon.svelte';
	import { devContentUrl } from '#lib/utils/index.ts';
	import { asset, resolve } from '$app/paths';

	const { data }: PageProps = $props();

	// Extract repository URL safely
	const repositoryUrl = $derived(
		data.project_url?.find((url: string) => url.startsWith('repository,'))?.split(', ')[1]
	);

	// [website].title in afterpython.toml, the strongest on-page SEO signal
	const pageTitle = $derived(data.site_title || (data.name ? `${data.name} - Home` : 'Home'));
</script>

<svelte:head>
	<title>{pageTitle}</title>
	{#if data.summary}
		<meta name="description" content={data.summary} />
		<!-- Open Graph -->
		<meta property="og:title" content={pageTitle} />
		<meta property="og:description" content={data.summary} />
		<meta property="og:type" content="website" />
		<meta property="og:image" content={asset('thumbnail.png')} />
		<!-- Twitter Card -->
		<meta name="twitter:card" content="summary_large_image" />
		<meta name="twitter:title" content={pageTitle} />
		<meta name="twitter:description" content={data.summary} />
	{/if}
</svelte:head>

{#if data.announcement}
	<Announcement content={data.announcement} />
{/if}

{#if data.metadataError}
	<!-- Error state: metadata.json is missing -->
	<section
		class="mt-[12vh] flex min-h-[60vh] flex-col items-center justify-center gap-6 px-4 text-center"
	>
		<div class="w-full max-w-2xl rounded-2xl border-2 border-pm500 bg-bg200 px-6 py-8 shadow-lg">
			<h1 class="mb-4 text-4xl font-bold text-pm500">500</h1>
			<p class="mb-2 text-left text-xl text-tx100">
				{data.metadataError}
			</p>
		</div>
	</section>
{:else}
	<!-- Normal state: metadata loaded successfully -->
	<!-- overflow-x-clip: the title letters slide in from 100px to the right; without it they widen the page mid-animation -->
	<section
		class="mt-[8vh] flex min-h-[60vh] flex-col items-center justify-center gap-6 overflow-x-clip px-4 text-center sm:mt-[12vh]"
	>
		<h1
			class="flex max-w-full flex-wrap justify-center gap-x-2 text-4xl font-bold tracking-tight text-tx50 sm:text-6xl md:text-7xl"
		>
			{#each data.name.split(' ') as word, wordIndex}
				<span class="inline-flex max-w-full flex-wrap justify-center">
					{#each word.split('') as char, charIndex}
						<span
							class="animate-slide-in inline-block opacity-0"
							style="animation-delay: {(wordIndex * word.length + charIndex) *
								0.05}s; animation-fill-mode: forwards;"
						>
							{char}
						</span>
					{/each}
				</span>
			{/each}
		</h1>
		<p class="max-w-2xl text-lg text-tx300 sm:text-xl md:text-2xl">
			{data.summary}
		</p>

		<div class="flex w-full max-w-xs flex-col gap-3 sm:w-auto sm:max-w-none sm:flex-row sm:gap-4">
			{#if repositoryUrl}
				<a
					href={repositoryUrl}
					target="_blank"
					rel="noopener noreferrer"
					class="group flex transform items-center justify-center gap-2 rounded-lg bg-yellow-400 px-6 py-3 font-semibold text-gray-900 shadow-lg transition-all duration-200 hover:scale-105 hover:bg-yellow-500 hover:shadow-xl dark:bg-yellow-400 dark:text-gray-900 dark:hover:bg-yellow-500"
				>
					<StarIcon size={20} filled={true} class="star-blink" />
					Star on GitHub
				</a>
			{/if}
			{#if data.contentTypes?.doc}
				<a
					href={devContentUrl('doc') || `${resolve('doc')}/`}
					rel="external noopener noreferrer"
					class="rounded-lg bg-pm500 px-6 py-3 text-center font-medium text-white transition-colors hover:bg-pm600"
				>
					Go to Documentation
				</a>
			{/if}
		</div>

		<!-- architecture diagram from afterpython/static/, switches with the site's theme like Logo.svelte -->
		<div class="w-full max-w-4xl">
			<img
				src={asset('pfund-architecture-light.svg')}
				alt="pfund architecture"
				class="w-full dark:hidden"
			/>
			<img
				src={asset('pfund-architecture-dark.svg')}
				alt="pfund architecture"
				class="hidden w-full dark:block"
			/>
		</div>

		{#if data.readme_py}
			<iframe
				src={resolve('readme_py/readme_py.html')}
				title="README"
				loading="lazy"
				class="mb-16 h-[80vh] w-full max-w-4xl rounded-2xl border border-bg300 bg-bg100 text-left shadow-lg sm:mb-28 md:h-[96vh]"
			></iframe>
		{:else if data.description}
			<div
				class="w-full max-w-4xl rounded-2xl border border-bg300 bg-bg100 px-4 py-6 text-left shadow-lg sm:px-6 sm:py-8"
			>
				<MarkdownRenderer content={data.description} />
			</div>
		{/if}
	</section>
{/if}

<style>
	@keyframes star-blink {
		0%,
		100% {
			opacity: 1;
			transform: scale(1);
		}
		50% {
			opacity: 0.6;
			transform: scale(1.2);
		}
	}

	:global(.star-blink) {
		animation: star-blink 1.5s ease-in-out infinite;
	}

	@keyframes slide-in {
		0% {
			opacity: 0;
			transform: translateX(100px) rotate(90deg);
		}
		100% {
			opacity: 1;
			transform: translateX(0) rotate(0deg);
		}
	}

	.animate-slide-in {
		animation: slide-in 0.6s cubic-bezier(0.34, 1.56, 0.64, 1);
	}
</style>
