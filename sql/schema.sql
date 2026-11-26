-- PostgreSQL schema for the project database.
-- Store the fixed benchmark workload once so its filter stays explicit.
CREATE TABLE workload (
    workload_id INTEGER PRIMARY KEY,
    model_name TEXT NOT NULL,
    scenario TEXT NOT NULL,
    accuracy_target TEXT NOT NULL,
    source_release TEXT NOT NULL,
    throughput_unit TEXT NOT NULL
);

-- Store each distinct system once; hardware values may remain unknown.
CREATE TABLE system (
    system_id TEXT PRIMARY KEY,
    system_name TEXT NOT NULL,
    vendor TEXT NOT NULL CHECK (vendor IN ('AMD', 'NVIDIA')),
    accelerator_description TEXT NOT NULL,
    accelerator_count INTEGER,
    memory_gb_per_accelerator INTEGER,
    source_reference TEXT NOT NULL
);

-- Keep one measured result per submission and connect it to both entities.
CREATE TABLE submission (
    submission_id TEXT PRIMARY KEY,
    workload_id INTEGER NOT NULL REFERENCES workload(workload_id),
    system_id TEXT NOT NULL REFERENCES system(system_id),
    submitter TEXT NOT NULL,
    throughput DOUBLE PRECISION NOT NULL CHECK (throughput >= 0),
    source_line INTEGER NOT NULL
);
