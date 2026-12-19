create table if not exists public.ingestion_health (
    dataset text primary key,
    status text not null,
    missing_hours integer,
    failed_since timestamptz,
    next_retry_at timestamptz,
    last_success_at timestamptz,
    last_validated_at timestamptz,
    checked_at timestamptz not null default now()
);
alter table public.ingestion_health enable row level security;
