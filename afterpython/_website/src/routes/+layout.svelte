<script lang="ts">
	import '../app.css';
	import type { LayoutProps } from './$types';
	import ThemeToggle from '#lib/components/ThemeToggle.svelte';
	import Logo from '#lib/components/Logo.svelte';
	import Footer from '#lib/components/Footer.svelte';
	import SearchBar from '#lib/components/SearchBar.svelte';
	import GitHubIcon from '#lib/components/GitHubIcon.svelte';
	import { devContentUrl } from '#lib/utils/index.ts';
	import { asset, resolve } from '$app/paths';
	import type { AssetPath } from '$app/types';
	import { afterNavigate } from '$app/navigation';

	let { data, children }: LayoutProps = $props();

	const faviconType = $derived(data.favicon?.endsWith('.svg') ? 'image/svg+xml' : 'image/x-icon');

	// Extract repository URL safely
	const repositoryUrl = $derived(
		data.project_url?.find((url: string) => url.startsWith('repository,'))?.split(', ')[1]
	);

	// Built once so the desktop row and the mobile menu always list the same links.
	// external: opens MyST-built pages (doc, api_reference) in a new tab, outside SvelteKit routing.
	type NavLink = { label: string; href: string; external?: boolean };
	const navLinks = $derived(
		[
			{ label: 'PFund.ai', href: 'https://pfund.ai', external: true },
			(devContentUrl('doc') || data.contentTypes?.doc) && {
				label: 'Documentation',
				href: devContentUrl('doc') || `${resolve('doc')}/`,
				external: true
			},
			data.contentTypes?.api_reference && {
				label: 'API Reference',
				href: `${resolve('api_reference')}/`,
				external: true
			},
			(devContentUrl('tutorial') || data.contentTypes?.tutorial) && {
				label: 'Tutorials',
				href: resolve('tutorial')
			},
			(devContentUrl('example') || data.contentTypes?.example) && {
				label: 'Examples',
				href: resolve('example')
			},
			(devContentUrl('guide') || data.contentTypes?.guide) && {
				label: 'Guides',
				href: resolve('guide')
			},
			(devContentUrl('blog') || data.contentTypes?.blog) && {
				label: 'Blog',
				href: resolve('blog')
			},
			data.contentTypes?.faq && { label: 'FAQs', href: resolve('faq') }
			// not yet built: Exercises (/exercises), Changelog (/changelog), Community (/community)
		].filter(Boolean) as NavLink[]
	);

	// Mobile menu; closed again on every navigation so it doesn't cover the next page.
	let menuOpen = $state(false);
	afterNavigate(() => (menuOpen = false));

	// Dynamic title from metadata
	const siteTitle = $derived(data.name + "'s Website" || 'AfterPython Project Website');
</script>

<svelte:window onkeydown={(e) => e.key === 'Escape' && (menuOpen = false)} />

<!-- onclick: closes the mobile menu; doc/api_reference open in a new tab, which fires no afterNavigate -->
{#snippet navLink(link: NavLink, className = '', onclick?: () => void)}
	{#if link.external}
		<a
			href={link.href}
			target="_blank"
			rel="external noopener noreferrer"
			class={className}
			{onclick}
		>
			{link.label}
		</a>
	{:else}
		<a href={link.href} data-sveltekit-preload-data class={className} {onclick}>{link.label}</a>
	{/if}
{/snippet}

<svelte:head>
	<title>{siteTitle}</title>
	<link rel="icon" type={faviconType} href={asset(data.favicon as AssetPath)} />
</svelte:head>

<div class="flex min-h-screen flex-col bg-bg50">
	<nav class="relative container mx-auto px-4 py-3 text-base font-medium text-tx50">
		<div class="flex items-center gap-4">
			<Logo size="md" text={data.name} logo={data.logo} logoDark={data.logo_dark} />
			<ul class="hidden flex-1 justify-center gap-6 whitespace-nowrap lg:flex xl:gap-10">
				{#each navLinks as link (link.label)}
					<li>{@render navLink(link)}</li>
				{/each}
			</ul>
			<div class="ml-auto flex items-center gap-2 lg:ml-0">
				<SearchBar />
				<GitHubIcon size={18} url={repositoryUrl} />
				<ThemeToggle />
				{#if navLinks.length > 0}
					<button
						type="button"
						class="flex h-9 w-9 items-center justify-center rounded-lg text-tx50 transition-all hover:opacity-70 lg:hidden"
						aria-label={menuOpen ? 'Close menu' : 'Open menu'}
						aria-expanded={menuOpen}
						aria-controls="mobile-nav"
						onclick={() => (menuOpen = !menuOpen)}
					>
						<svg
							xmlns="http://www.w3.org/2000/svg"
							fill="none"
							viewBox="0 0 24 24"
							stroke-width="1.5"
							stroke="currentColor"
							width="20"
							height="20"
							class="h-5 w-5"
						>
							{#if menuOpen}
								<path stroke-linecap="round" stroke-linejoin="round" d="M6 18 18 6M6 6l12 12" />
							{:else}
								<path
									stroke-linecap="round"
									stroke-linejoin="round"
									d="M3.75 6.75h16.5M3.75 12h16.5m-16.5 5.25h16.5"
								/>
							{/if}
						</svg>
					</button>
				{/if}
			</div>
		</div>
		{#if menuOpen}
			<ul
				id="mobile-nav"
				class="absolute inset-x-4 top-full z-50 flex flex-col rounded-xl border border-bg300 bg-bg100 py-2 shadow-lg lg:hidden"
			>
				{#each navLinks as link (link.label)}
					<li>
						{@render navLink(link, 'block px-4 py-3 hover:bg-bg200', () => (menuOpen = false))}
					</li>
				{/each}
			</ul>
		{/if}
	</nav>

	{@render children()}

	<Footer
		projectName={data.name}
		projectSummary={data.summary}
		contentTypes={data.contentTypes}
		{repositoryUrl}
	/>
</div>
