DROP TABLE IF EXISTS incidents;
DROP TABLE IF EXISTS deployments;
DROP TABLE IF EXISTS builds;
DROP TABLE IF EXISTS projects;

CREATE TABLE projects (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    language TEXT NOT NULL,
    owner TEXT NOT NULL,
    active INTEGER NOT NULL CHECK (active IN (0, 1))
);

CREATE TABLE builds (
    id INTEGER PRIMARY KEY,
    project_id INTEGER NOT NULL REFERENCES projects(id),
    branch TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'passed', 'failed')),
    duration_seconds INTEGER,
    created_at TEXT NOT NULL
);

CREATE TABLE deployments (
    id INTEGER PRIMARY KEY,
    project_id INTEGER NOT NULL REFERENCES projects(id),
    environment TEXT NOT NULL CHECK (environment IN ('staging', 'production')),
    version TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending', 'healthy', 'failed', 'rolled_back')),
    deployed_at TEXT NOT NULL
);

CREATE TABLE incidents (
    id INTEGER PRIMARY KEY,
    project_id INTEGER NOT NULL REFERENCES projects(id),
    severity TEXT NOT NULL CHECK (severity IN ('low', 'medium', 'high', 'critical')),
    title TEXT NOT NULL,
    resolved INTEGER NOT NULL CHECK (resolved IN (0, 1)),
    opened_at TEXT NOT NULL
);

INSERT INTO projects VALUES
    (1, 'atlas-api', 'python', 'maya', 1),
    (2, 'orbit-web', 'typescript', 'liam', 1),
    (3, 'legacy-worker', 'python', 'noah', 0),
    (4, 'signal-service', 'go', 'ava', 1);

INSERT INTO builds VALUES
    (1, 1, 'main', 'passed', 184, '2026-08-20T09:00:00Z'),
    (2, 1, 'feature/auth', 'failed', 91, '2026-08-21T10:30:00Z'),
    (3, 2, 'main', 'passed', 242, '2026-08-21T11:00:00Z'),
    (4, 4, 'main', 'running', NULL, '2026-08-23T08:45:00Z');

INSERT INTO deployments VALUES
    (1, 1, 'production', 'v2.4.0', 'healthy', '2026-08-20T12:00:00Z'),
    (2, 2, 'staging', 'v1.9.3-rc1', 'failed', '2026-08-21T12:30:00Z'),
    (3, 4, 'production', 'v3.1.0', 'rolled_back', '2026-08-22T17:10:00Z');

INSERT INTO incidents VALUES
    (1, 1, 'high', 'Elevated API latency', 1, '2026-08-18T14:00:00Z'),
    (2, 2, 'medium', 'Broken asset links', 0, '2026-08-22T09:15:00Z'),
    (3, 4, 'critical', 'Dropped event messages', 0, '2026-08-23T07:40:00Z');
