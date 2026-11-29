// page statique : la recherche se fait dans le navigateur, via l'API
export const prerender = true;
// /benchmarks/ → build/benchmarks/index.html, servi tel quel par FastAPI et Caddy
export const trailingSlash = 'always';
