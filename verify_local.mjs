// Production checks are the default. The isolated Stage 1 tests require explicit opt-in.
if (process.argv.includes('--synthetic')) await import('./verify_synthetic.mjs');
else await import('./verify_trained.mjs');
