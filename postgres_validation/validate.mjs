import fs from 'node:fs';
import { PGlite } from '@electric-sql/pglite';

const records = JSON.parse(fs.readFileSync(0, 'utf8'));
const schema = fs.readFileSync(new URL('../sql/schema.sql', import.meta.url), 'utf8');
const db = new PGlite();

try {
  await db.exec(schema);
  await db.query(
    'INSERT INTO workload VALUES ($1, $2, $3, $4, $5, $6)',
    [1, 'Llama 2 70B', 'Server', '99%', 'v5.1', 'Tokens/s'],
  );

  for (const system of records.systems) {
    await db.query(
      `INSERT INTO system VALUES ($1, $2, $3, $4, $5, $6, $7)
       ON CONFLICT (system_id) DO NOTHING`,
      [
        system.system_id,
        system.system_name,
        system.vendor,
        system.accelerator_description,
        system.accelerator_count,
        system.memory_gb_per_accelerator,
        'official comparison table',
      ],
    );
  }

  for (const submission of records.submissions) {
    await db.query(
      'INSERT INTO submission VALUES ($1, $2, $3, $4, $5, $6)',
      [
        submission.submission_id,
        1,
        submission.system_id,
        submission.submitter,
        submission.throughput,
        submission.source_line,
      ],
    );
  }

  const counts = (await db.query(`
    SELECT
      (SELECT COUNT(*) FROM workload) AS workloads,
      (SELECT COUNT(*) FROM system) AS systems,
      (SELECT COUNT(*) FROM submission) AS submissions
  `)).rows[0];
  const summary = (await db.query(`
    SELECT s.vendor, COUNT(*) AS count, AVG(b.throughput) AS mean,
           MIN(b.throughput) AS min, MAX(b.throughput) AS max
    FROM submission AS b
    JOIN system AS s ON s.system_id = b.system_id
    JOIN workload AS w ON w.workload_id = b.workload_id
    WHERE w.model_name = 'Llama 2 70B'
      AND w.scenario = 'Server'
      AND w.accuracy_target = '99%'
    GROUP BY s.vendor ORDER BY s.vendor
  `)).rows;

  let foreignKeyRejected = false;
  try {
    await db.query(
      "INSERT INTO submission VALUES ('invalid-fk-check', 999, 'missing-system', 'test', 1, 1)",
    );
  } catch {
    foreignKeyRejected = true;
  }

  const expected = {
    AMD: { count: 16, mean: 43098.85, min: 24532.7, max: 153076 },
    NVIDIA: { count: 27, mean: 63629.270370370374, min: 13736.1, max: 122274 },
  };
  const errors = [];
  if (Number(counts.workloads) !== 1 || Number(counts.systems) !== 41 || Number(counts.submissions) !== 43) {
    errors.push(`unexpected table counts: ${JSON.stringify(counts)}`);
  }
  if (!foreignKeyRejected) errors.push('invalid foreign-key insert was accepted');
  for (const row of summary) {
    const want = expected[row.vendor];
    if (!want || Number(row.count) !== want.count || Number(row.min) !== want.min ||
        Number(row.max) !== want.max || Math.abs(Number(row.mean) - want.mean) > 1e-7) {
      errors.push(`unexpected ${row.vendor} summary: ${JSON.stringify(row)}`);
    }
  }

  console.log(JSON.stringify({
    engine: 'PGlite 0.5.4 (PostgreSQL compiled to WebAssembly)',
    counts,
    summary,
    invalid_foreign_key_rejected: foreignKeyRejected,
    passed: errors.length === 0,
    errors,
  }, null, 2));
  if (errors.length) process.exitCode = 1;
} finally {
  await db.close();
}
