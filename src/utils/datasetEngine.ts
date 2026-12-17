import * as XLSX from 'xlsx';

export type DataRow = Record<string, string | number | null>;

export type ColumnType = 'numeric' | 'categorical' | 'boolean' | 'empty';

export interface ColumnProfile {
  name: string;
  type: ColumnType;
  missingCount: number;
  missingPct: number;
  uniqueCount: number;
  count: number;
  validCount: number;
  infiniteCount: number;
  mixedTypeCount: number;
  zeroCount: number;
  isEmpty: boolean;
  isConstant: boolean;
  isIdentifier: boolean;
  identifierReason?: string;
  min?: number;
  max?: number;
  mean?: number;
  median?: number;
  variance?: number;
  std?: number;
  skewness?: number;
  q1?: number;
  q3?: number;
  iqr?: number;
  lowFence?: number;
  highFence?: number;
  outlierCount?: number;
  zOutlierCount?: number;
  mode?: string;
  topCategories?: { value: string; count: number }[];
  meaningNote: string;
}

export interface ParsedDataset {
  fileName: string;
  headers: string[];
  rows: DataRow[];
  totalRowsInFile?: number;
  truncated?: boolean;
  unnamedHeaderCount?: number;
}

export interface RemovalSuggestion {
  column: string;
  reason: string;
  category: 'empty' | 'constant' | 'identifier' | 'high-missing';
  severity: 'high' | 'medium';
}

export interface ClassImbalanceReport {
  targetCol: string;
  totalValid: number;
  classes: { label: string; count: number; pct: number }[];
  ratio: number;
  severity: 'balanced' | 'moderate' | 'severe';
  note: string;
}

export interface DatasetQualityAudit {
  totalRows: number;
  totalCols: number;
  totalCells: number;
  totalMissingCells: number;
  totalMissingPct: number;
  emptyColumns: string[];
  constantColumns: string[];
  identifierColumns: string[];
  infiniteColumns: { column: string; count: number }[];
  mixedTypeColumns: { column: string; count: number }[];
  duplicateRowCount: number;
  duplicateRowPct: number;
  duplicateRowIndices: number[];
  removalSuggestions: RemovalSuggestion[];
}

const MAX_LOADED_ROWS = 10000;

function isMissingCell(val: unknown): boolean {
  if (val === undefined || val === null) return true;
  const s = String(val).trim();
  if (s === '') return true;
  const lower = s.toLowerCase();
  return lower === 'nan' || lower === 'null' || lower === 'na' || lower === 'n/a' || lower === 'none';
}

function isInfiniteString(val: unknown): boolean {
  if (typeof val === 'number') return !Number.isFinite(val) && !Number.isNaN(val);
  if (typeof val !== 'string') return false;
  const lower = val.trim().toLowerCase();
  return lower === 'inf' || lower === '-inf' || lower === '+inf' || lower === 'infinity' || lower === '-infinity' || lower === '+infinity';
}

export function parseUploadedFile(file: File): Promise<ParsedDataset> {
  return new Promise((resolve, reject) => {
    const ext = file.name.split('.').pop()?.toLowerCase() ?? '';
    if (!['csv', 'xlsx', 'xls'].includes(ext)) {
      reject(new Error('Unsupported file format. Please upload a .csv, .xlsx, or .xls file.'));
      return;
    }

    const reader = new FileReader();
    reader.onerror = () => reject(new Error('Failed to read the selected file.'));
    reader.onload = (e) => {
      try {
        const data = e.target?.result;
        if (!data) {
          reject(new Error('The uploaded file appears to be empty.'));
          return;
        }
        const workbook = XLSX.read(data, { type: ext === 'csv' ? 'string' : 'array' });
        const firstSheetName = workbook.SheetNames[0];
        if (!firstSheetName) {
          reject(new Error('No worksheet found inside the uploaded file.'));
          return;
        }
        const sheet = workbook.Sheets[firstSheetName];

        // Read as 2D array first so trailing or blank headers (e.g. col 33 "Unnamed: 32") are NEVER dropped silently
        const matrix = XLSX.utils.sheet_to_json<unknown[]>(sheet, { header: 1, defval: null });
        if (matrix.length < 6) {
          reject(new Error('Dataset must contain a header row and at least 5 data rows for ML training and splitting.'));
          return;
        }

        const rawHeaderRow = matrix[0] ?? [];
        const maxWidth = matrix.slice(0, Math.min(matrix.length, 200)).reduce((m, r) => Math.max(m, r.length), rawHeaderRow.length);

        const seenNames: Record<string, number> = {};
        let unnamedHeaderCount = 0;
        const headers: string[] = [];

        for (let c = 0; c < maxWidth; c++) {
          const rawName = rawHeaderRow[c] === null || rawHeaderRow[c] === undefined ? '' : String(rawHeaderRow[c]).trim();
          let baseName = rawName;
          if (!baseName) {
            unnamedHeaderCount++;
            baseName = `Unnamed_${c}`;
          }
          if (seenNames[baseName] !== undefined) {
            seenNames[baseName]++;
            baseName = `${baseName}_${seenNames[baseName]}`;
          } else {
            seenNames[baseName] = 0;
          }
          headers.push(baseName);
        }

        if (headers.length < 2) {
          reject(new Error('Dataset must contain at least 2 columns.'));
          return;
        }

        const dataRowsRaw = matrix.slice(1).filter((r) => r.some((cell) => !isMissingCell(cell)));
        if (dataRowsRaw.length < 5) {
          reject(new Error('Dataset must contain at least 5 non-empty rows.'));
          return;
        }

        const truncated = dataRowsRaw.length > MAX_LOADED_ROWS;
        const limited = dataRowsRaw.slice(0, MAX_LOADED_ROWS);

        const rows: DataRow[] = limited.map((rawArr) => {
          const clean: DataRow = {};
          headers.forEach((h, cIdx) => {
            const val = rawArr[cIdx];
            if (isMissingCell(val)) {
              clean[h] = null;
            } else if (isInfiniteString(val)) {
              clean[h] = String(val).trim().startsWith('-') ? '-Infinity' : 'Infinity';
            } else if (typeof val === 'number' && Number.isFinite(val)) {
              clean[h] = val;
            } else {
              const s = String(val).trim();
              const num = Number(s);
              if (s !== '' && Number.isFinite(num) && !/^0\d+/.test(s)) {
                clean[h] = num;
              } else {
                clean[h] = s;
              }
            }
          });
          return clean;
        });

        resolve({
          fileName: file.name,
          headers,
          rows,
          totalRowsInFile: dataRowsRaw.length,
          truncated,
          unnamedHeaderCount,
        });
      } catch (err) {
        reject(err instanceof Error ? err : new Error('Could not parse file as tabular dataset.'));
      }
    };

    if (ext === 'csv') {
      reader.readAsText(file);
    } else {
      reader.readAsArrayBuffer(file);
    }
  });
}

function inferCautiousMeaning(
  colName: string,
  type: ColumnType,
  isEmpty: boolean,
  isConstant: boolean,
  isIdentifier: boolean,
): string {
  if (isEmpty) {
    return 'Completely empty column (100% missing values — carries zero information; candidate for removal).';
  }
  if (isConstant) {
    return 'Constant column (only 1 distinct non-missing value — zero variance; candidate for removal).';
  }
  if (isIdentifier) {
    return 'Detected unique row identifier (every non-missing entry is unique or ID-like — should be excluded from ML features X to prevent memorization).';
  }
  const lower = colName.toLowerCase();
  if (lower.includes('price') || lower.includes('cost') || lower.includes('salary') || lower.includes('income')) {
    return 'Likely monetary/economic quantity (inferred from column name; confirm currency & units).';
  }
  if (lower.includes('age') || lower.includes('year') || lower.includes('exp')) {
    return 'Likely time or age measurement (inferred from column name).';
  }
  if (lower.includes('score') || lower.includes('marks') || lower.includes('grade') || lower.includes('gpa')) {
    return 'Likely performance score or rating (inferred from column name).';
  }
  if (lower.includes('target') || lower.includes('label') || lower.includes('placed') || lower.includes('churn') || lower.includes('diagnosis')) {
    return 'Candidate target/label column (inferred from name; you choose the actual target).';
  }
  if (type === 'numeric') {
    return 'Observed numeric measurement (exact domain meaning depends on your data source — not guessed).';
  }
  if (type === 'boolean') {
    return 'Observed binary/boolean attribute (2 distinct values).';
  }
  return 'Observed categorical attribute (exact domain meaning depends on your data source — not guessed).';
}

export function profileDataset(headers: string[], rows: DataRow[]): ColumnProfile[] {
  const totalRows = rows.length;
  return headers.map((name) => {
    const rawVals = rows.map((r) => r[name]);
    const nonMissing = rawVals.filter((v) => !isMissingCell(v));
    const missingCount = totalRows - nonMissing.length;
    const missingPct = totalRows > 0 ? (missingCount / totalRows) * 100 : 0;

    let infiniteCount = 0;
    const finiteNonMissing: (string | number)[] = [];
    nonMissing.forEach((v) => {
      if (isInfiniteString(v)) {
        infiniteCount++;
      } else {
        finiteNonMissing.push(v as string | number);
      }
    });

    const numericVals: number[] = [];
    let nonNumericStrings = 0;
    finiteNonMissing.forEach((v) => {
      const n = typeof v === 'number' ? v : Number(v);
      if (Number.isFinite(n)) {
        numericVals.push(n);
      } else {
        nonNumericStrings++;
      }
    });

    const isEmpty = nonMissing.length === 0;
    const isNumeric = !isEmpty && finiteNonMissing.length > 0 && numericVals.length / finiteNonMissing.length >= 0.85;
    const mixedTypeCount = isNumeric ? nonNumericStrings : (numericVals.length > 0 && nonNumericStrings > 0 ? Math.min(numericVals.length, nonNumericStrings) : 0);

    const uniqueStrs = new Set(nonMissing.map((v) => String(v)));
    const uniqueCount = uniqueStrs.size;
    const isConstant = !isEmpty && uniqueCount <= 1;

    const lower = name.toLowerCase();
    const isIdNamed = /(^id$|_id$|^index$|^row_?id$|^serial$|^uuid$|^unnamed)/.test(lower);
    const isAllUniqueIds =
      !isEmpty &&
      nonMissing.length >= 10 &&
      uniqueCount === nonMissing.length &&
      (isIdNamed || (!isNumeric && nonNumericStrings > 0) || (isNumeric && numericVals.every((v) => Number.isInteger(v))));

    // Numeric continuous features (e.g. floats with 569 unique measurements in Breast Cancer) must NOT be misclassified as IDs!
    const hasDecimal = numericVals.some((v) => !Number.isInteger(v));
    const isIdentifier = !isEmpty && !hasDecimal && (isIdNamed && uniqueCount / Math.max(1, nonMissing.length) >= 0.9 || isAllUniqueIds);
    const identifierReason = isIdentifier
      ? isIdNamed
        ? `Column "${name}" has an identifier name and ${uniqueCount}/${nonMissing.length} unique values.`
        : `All ${uniqueCount} integer/string values in "${name}" are strictly unique (100% cardinality).`
      : undefined;

    const freq: Record<string, number> = {};
    nonMissing.forEach((v) => {
      const k = String(v);
      freq[k] = (freq[k] || 0) + 1;
    });
    const sortedFreq = Object.entries(freq).sort((a, b) => b[1] - a[1]);
    const mode = sortedFreq[0]?.[0];

    if (isEmpty) {
      return {
        name,
        type: 'empty',
        missingCount,
        missingPct,
        uniqueCount: 0,
        count: totalRows,
        validCount: 0,
        infiniteCount,
        mixedTypeCount: 0,
        zeroCount: 0,
        isEmpty: true,
        isConstant: false,
        isIdentifier: false,
        meaningNote: inferCautiousMeaning(name, 'empty', true, false, false),
      };
    }

    if (isNumeric && numericVals.length > 0) {
      const sorted = [...numericVals].sort((a, b) => a - b);
      const n = sorted.length;
      const min = sorted[0];
      const max = sorted[n - 1];
      const mean = sorted.reduce((a, b) => a + b, 0) / n;
      const median = n % 2 === 1 ? sorted[(n - 1) / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) / 2;
      const variance = sorted.reduce((s, v) => s + (v - mean) ** 2, 0) / Math.max(1, n - 1);
      const std = Math.sqrt(variance);
      const m3 = sorted.reduce((s, v) => s + (v - mean) ** 3, 0) / n;
      const skewness = std > 1e-9 ? m3 / std ** 3 : 0;
      const zeroCount = sorted.filter((v) => v === 0).length;

      const q1 = sorted[Math.floor((n - 1) * 0.25)];
      const q3 = sorted[Math.floor((n - 1) * 0.75)];
      const iqr = q3 - q1;
      const lowFence = q1 - 1.5 * iqr;
      const highFence = q3 + 1.5 * iqr;
      const outlierCount = iqr > 0 ? sorted.filter((v) => v < lowFence || v > highFence).length : 0;
      const zOutlierCount = std > 1e-9 ? sorted.filter((v) => Math.abs((v - mean) / std) > 2.5).length : 0;

      return {
        name,
        type: 'numeric',
        missingCount,
        missingPct,
        uniqueCount,
        count: totalRows,
        validCount: n,
        infiniteCount,
        mixedTypeCount,
        zeroCount,
        isEmpty: false,
        isConstant,
        isIdentifier,
        identifierReason,
        min,
        max,
        mean,
        median,
        variance,
        std,
        skewness,
        q1,
        q3,
        iqr,
        lowFence,
        highFence,
        outlierCount,
        zOutlierCount,
        mode,
        meaningNote: inferCautiousMeaning(name, 'numeric', false, isConstant, isIdentifier),
      };
    }

    const type: ColumnType = uniqueCount <= 2 ? 'boolean' : 'categorical';
    return {
      name,
      type,
      missingCount,
      missingPct,
      uniqueCount,
      count: totalRows,
      validCount: nonMissing.length,
      infiniteCount,
      mixedTypeCount,
      zeroCount: 0,
      isEmpty: false,
      isConstant,
      isIdentifier,
      identifierReason,
      mode,
      topCategories: sortedFreq.slice(0, 8).map(([value, count]) => ({ value, count })),
      meaningNote: inferCautiousMeaning(name, type, false, isConstant, isIdentifier),
    };
  });
}

export function analyzeDuplicates(headers: string[], rows: DataRow[]): { count: number; pct: number; indices: number[] } {
  const seen = new Set<string>();
  const indices: number[] = [];
  rows.forEach((r, idx) => {
    const key = headers.map((h) => String(r[h] ?? '__NULL__')).join('|~|');
    if (seen.has(key)) indices.push(idx + 1);
    else seen.add(key);
  });
  return {
    count: indices.length,
    pct: rows.length > 0 ? (indices.length / rows.length) * 100 : 0,
    indices,
  };
}

export function countDuplicateRows(headers: string[], rows: DataRow[]): number {
  return analyzeDuplicates(headers, rows).count;
}

export function auditDatasetQuality(headers: string[], rows: DataRow[], profiles: ColumnProfile[]): DatasetQualityAudit {
  const totalRows = rows.length;
  const totalCols = headers.length;
  const totalCells = totalRows * totalCols;
  const totalMissingCells = profiles.reduce((s, p) => s + p.missingCount, 0);
  const totalMissingPct = totalCells > 0 ? (totalMissingCells / totalCells) * 100 : 0;

  const emptyColumns = profiles.filter((p) => p.isEmpty).map((p) => p.name);
  const constantColumns = profiles.filter((p) => p.isConstant && !p.isEmpty).map((p) => p.name);
  const identifierColumns = profiles.filter((p) => p.isIdentifier && !p.isEmpty).map((p) => p.name);
  const infiniteColumns = profiles.filter((p) => p.infiniteCount > 0).map((p) => ({ column: p.name, count: p.infiniteCount }));
  const mixedTypeColumns = profiles.filter((p) => p.mixedTypeCount > 0).map((p) => ({ column: p.name, count: p.mixedTypeCount }));
  const dup = analyzeDuplicates(headers, rows);

  const removalSuggestions: RemovalSuggestion[] = [];
  profiles.forEach((p) => {
    if (p.isEmpty) {
      removalSuggestions.push({
        column: p.name,
        category: 'empty',
        severity: 'high',
        reason: '100% missing (empty column — often an unnamed trailing CSV delimiter). Zero predictive value.',
      });
    } else if (p.isConstant) {
      removalSuggestions.push({
        column: p.name,
        category: 'constant',
        severity: 'high',
        reason: `Constant column (only 1 unique value "${p.mode ?? ''}"). Zero variance — cannot separate samples.`,
      });
    } else if (p.isIdentifier) {
      removalSuggestions.push({
        column: p.name,
        category: 'identifier',
        severity: 'high',
        reason: p.identifierReason || 'Unique row identifier — causes overfitting / ID memorization if included in X.',
      });
    } else if (p.missingPct >= 50) {
      removalSuggestions.push({
        column: p.name,
        category: 'high-missing',
        severity: 'medium',
        reason: `${p.missingPct.toFixed(1)}% missing values — verify whether to exclude or impute carefully.`,
      });
    }
  });

  return {
    totalRows,
    totalCols,
    totalCells,
    totalMissingCells,
    totalMissingPct,
    emptyColumns,
    constantColumns,
    identifierColumns,
    infiniteColumns,
    mixedTypeColumns,
    duplicateRowCount: dup.count,
    duplicateRowPct: dup.pct,
    duplicateRowIndices: dup.indices,
    removalSuggestions,
  };
}

export function analyzeClassImbalance(targetCol: string | null, rows: DataRow[], profiles: ColumnProfile[]): ClassImbalanceReport | null {
  if (!targetCol) return null;
  const prof = profiles.find((p) => p.name === targetCol);
  if (!prof || (prof.type === 'numeric' && prof.uniqueCount > 10)) return null;

  const counts: Record<string, number> = {};
  let totalValid = 0;
  rows.forEach((r) => {
    if (isMissingCell(r[targetCol])) return;
    const lbl = String(r[targetCol]);
    counts[lbl] = (counts[lbl] || 0) + 1;
    totalValid++;
  });
  const classes = Object.entries(counts)
    .sort((a, b) => b[1] - a[1])
    .map(([label, count]) => ({
      label,
      count,
      pct: totalValid > 0 ? (count / totalValid) * 100 : 0,
    }));
  if (classes.length < 2) return null;
  const maxC = classes[0].count;
  const minC = classes[classes.length - 1].count || 1;
  const ratio = Number((maxC / minC).toFixed(2));
  const severity: ClassImbalanceReport['severity'] = ratio > 3 ? 'severe' : ratio > 1.5 ? 'moderate' : 'balanced';
  const note =
    severity === 'severe'
      ? `Severe class imbalance (${ratio}:1 majority-to-minority ratio). Enable Stratified Split and inspect F1, Precision-Recall AUC & Confusion Matrix rather than raw Accuracy alone.`
      : severity === 'moderate'
      ? `Moderate class imbalance (${ratio}:1 ratio). Keep Stratified Split active so Train and Test preserve exact class proportions.`
      : `Well-balanced classes (${ratio}:1 ratio). Stratified Split preserves distribution cleanly.`;

  return { targetCol, totalValid, classes, ratio, severity, note };
}

export interface OutlierRecord {
  rowIndex: number; // 1-based row number in dataset
  column: string;
  value: number;
  zScore: number;
  iqrFlag: boolean;
  zFlag: boolean;
  zExtremeFlag: boolean;
  reason: string;
  rowSnapshot: DataRow;
}

export interface ColumnOutlierSummary {
  column: string;
  q1: number;
  median: number;
  q3: number;
  iqr: number;
  lowFence: number;
  highFence: number;
  mean: number;
  std: number;
  iqrCount: number;
  zCount: number;
  min: number;
  max: number;
}

export interface OutlierAnalysisSummary {
  totalFlaggedCells: number;
  uniqueFlaggedRows: number;
  iqrFlaggedCount: number;
  zScore25FlaggedCount: number;
  zScore30FlaggedCount: number;
  perColumn: ColumnOutlierSummary[];
  records: OutlierRecord[];
}

export function analyzeOutliers(headers: string[], rows: DataRow[], profiles: ColumnProfile[]): OutlierAnalysisSummary {
  const numericProfiles = profiles.filter((p) => p.type === 'numeric' && headers.includes(p.name));
  const records: OutlierRecord[] = [];
  const rowSet = new Set<number>();
  let iqrFlaggedCount = 0;
  let zScore25FlaggedCount = 0;
  let zScore30FlaggedCount = 0;

  const perColumn: ColumnOutlierSummary[] = numericProfiles.map((p) => {
    const q1 = p.q1 ?? 0;
    const median = p.median ?? 0;
    const q3 = p.q3 ?? 0;
    const iqr = p.iqr ?? 0;
    const lowFence = p.lowFence ?? q1 - 1.5 * iqr;
    const highFence = p.highFence ?? q3 + 1.5 * iqr;
    const mean = p.mean ?? 0;
    const std = p.std ?? 0;
    let colIqrCount = 0;
    let colZCount = 0;

    rows.forEach((row, idx) => {
      const raw = row[p.name];
      if (isMissingCell(raw) || isInfiniteString(raw)) return;
      const val = typeof raw === 'number' ? raw : Number(raw);
      if (!Number.isFinite(val)) return;

      const iqrFlag = iqr > 0 && (val < lowFence || val > highFence);
      const zScore = std > 1e-9 ? (val - mean) / std : 0;
      const absZ = Math.abs(zScore);
      const zFlag = absZ > 2.5;
      const zExtremeFlag = absZ > 3.0;

      if (iqrFlag) {
        colIqrCount++;
        iqrFlaggedCount++;
      }
      if (zFlag) {
        colZCount++;
        zScore25FlaggedCount++;
      }
      if (zExtremeFlag) {
        zScore30FlaggedCount++;
      }

      if (iqrFlag || zFlag) {
        rowSet.add(idx);
        const reasons: string[] = [];
        if (iqrFlag) {
          reasons.push(val < lowFence ? `Below IQR lower fence (${lowFence.toFixed(2)})` : `Above IQR upper fence (${highFence.toFixed(2)})`);
        }
        if (zFlag) {
          reasons.push(`|Z| = ${absZ.toFixed(2)} (${zExtremeFlag ? '> 3.0 extreme' : '> 2.5 unusual'})`);
        }
        records.push({
          rowIndex: idx + 1,
          column: p.name,
          value: val,
          zScore,
          iqrFlag,
          zFlag,
          zExtremeFlag,
          reason: reasons.join(' & '),
          rowSnapshot: row,
        });
      }
    });

    return {
      column: p.name,
      q1,
      median,
      q3,
      iqr,
      lowFence,
      highFence,
      mean,
      std,
      iqrCount: colIqrCount,
      zCount: colZCount,
      min: p.min ?? 0,
      max: p.max ?? 0,
    };
  });

  return {
    totalFlaggedCells: records.length,
    uniqueFlaggedRows: rowSet.size,
    iqrFlaggedCount,
    zScore25FlaggedCount,
    zScore30FlaggedCount,
    perColumn,
    records,
  };
}

export interface CleaningOptions {
  dropDuplicates: boolean;
  numericImputation: 'mean' | 'median' | 'drop';
  categoricalImputation: 'mode' | 'drop';
  outlierStrategy: 'none' | 'cap-iqr' | 'remove-iqr' | 'cap-zscore' | 'remove-zscore' | 'log1p-outliers';
}

export interface FittedCleaningParam {
  column: string;
  action: string;
  learnedOnTrain: string;
}

export interface SplitCleanResult {
  trainRows: DataRow[];
  testRows: DataRow[];
  log: string[];
  fittedParams: FittedCleaningParam[];
}

// Row-level pre-split cleaning ONLY (no distribution statistics or averages computed!)
export function applyPreSplitRowDeduplication(
  headers: string[],
  rows: DataRow[],
  options: Pick<CleaningOptions, 'dropDuplicates' | 'numericImputation' | 'categoricalImputation'>,
  targetCol?: string | null,
): { rows: DataRow[]; log: string[] } {
  const log: string[] = [];
  let work = rows.map((r) => ({ ...r }));

  if (options.dropDuplicates) {
    const seen = new Set<string>();
    const deduped: DataRow[] = [];
    for (const r of work) {
      const key = headers.map((h) => String(r[h] ?? '__NULL__')).join('|~|');
      if (!seen.has(key)) {
        seen.add(key);
        deduped.push(r);
      }
    }
    const removed = work.length - deduped.length;
    work = deduped;
    log.push(`Pre-split exact duplicate check: removed ${removed} duplicate row(s).`);
  }

  // Drop rows missing the supervised target column (cannot train/evaluate without y label)
  if (targetCol && headers.includes(targetCol)) {
    const before = work.length;
    work = work.filter((r) => !isMissingCell(r[targetCol]) && !isInfiniteString(r[targetCol]));
    const droppedY = before - work.length;
    if (droppedY > 0) {
      log.push(`Removed ${droppedY} row(s) with missing or infinite Target "${targetCol}".`);
    }
  }

  return { rows: work, log };
}

// LEAKAGE-FREE CLEANING: learns ALL imputation statistics & outlier fences/caps STRICTLY on trainRows,
// then applies identical rules to BOTH trainRows and testRows.
export function fitCleanOnTrainAndTransform(
  headers: string[],
  rawTrainRows: DataRow[],
  rawTestRows: DataRow[],
  options: CleaningOptions,
  targetCol?: string | null,
): SplitCleanResult {
  const log: string[] = [];
  const fittedParams: FittedCleaningParam[] = [];
  let trainWork = rawTrainRows.map((r) => ({ ...r }));
  let testWork = rawTestRows.map((r) => ({ ...r }));

  // Profile ONLY trainRows to ensure ZERO test-set leakage!
  const trainProfiles = profileDataset(headers, trainWork);

  // Convert infinite cells in numeric columns to null so they get cleanly imputed/dropped
  trainProfiles.forEach((p) => {
    if (p.type === 'numeric' && p.infiniteCount > 0) {
      trainWork.forEach((r) => {
        if (isInfiniteString(r[p.name])) r[p.name] = null;
      });
      testWork.forEach((r) => {
        if (isInfiniteString(r[p.name])) r[p.name] = null;
      });
      log.push(`Column "${p.name}": converted infinite entries to NULL for safe imputation.`);
    }
  });

  // Row-wise missing drop (row-wise predicate — zero distribution leakage)
  if (options.numericImputation === 'drop' || options.categoricalImputation === 'drop') {
    const rowPredicate = (r: DataRow) =>
      headers.every((h) => {
        const prof = trainProfiles.find((p) => p.name === h);
        if (prof?.isEmpty) return true;
        const isNull = isMissingCell(r[h]);
        if (!isNull) return true;
        if (prof?.type === 'numeric' && options.numericImputation === 'drop') return false;
        if (prof?.type !== 'numeric' && options.categoricalImputation === 'drop') return false;
        return true;
      });
    const bTr = trainWork.length;
    const bTe = testWork.length;
    trainWork = trainWork.filter(rowPredicate);
    testWork = testWork.filter(rowPredicate);
    log.push(`Row-wise missing removal: dropped ${bTr - trainWork.length} train & ${bTe - testWork.length} test incomplete row(s).`);
  }

  // Impute numeric & categorical columns using parameters learned STRICTLY from trainWork
  let trainImputed = 0;
  let testImputed = 0;
  trainProfiles.forEach((prof) => {
    if (prof.isEmpty) return;
    if (prof.type === 'numeric' && options.numericImputation !== 'drop') {
      const fillVal = options.numericImputation === 'mean' ? (prof.mean ?? 0) : (prof.median ?? 0);
      const rounded = Number(fillVal.toFixed(4));
      let colCount = 0;
      trainWork.forEach((r) => {
        if (isMissingCell(r[prof.name])) {
          r[prof.name] = rounded;
          trainImputed++;
          colCount++;
        }
      });
      testWork.forEach((r) => {
        if (isMissingCell(r[prof.name])) {
          r[prof.name] = rounded;
          testImputed++;
          colCount++;
        }
      });
      if (colCount > 0) {
        log.push(`Numeric "${prof.name}": imputed ${colCount} cell(s) using train ${options.numericImputation} = ${rounded}.`);
        fittedParams.push({ column: prof.name, action: `Impute (${options.numericImputation})`, learnedOnTrain: String(rounded) });
      }
    } else if (prof.type !== 'numeric' && options.categoricalImputation !== 'drop') {
      const fillVal = prof.mode ?? 'Unknown';
      let colCount = 0;
      trainWork.forEach((r) => {
        if (isMissingCell(r[prof.name])) {
          r[prof.name] = fillVal;
          trainImputed++;
          colCount++;
        }
      });
      testWork.forEach((r) => {
        if (isMissingCell(r[prof.name])) {
          r[prof.name] = fillVal;
          testImputed++;
          colCount++;
        }
      });
      if (colCount > 0) {
        log.push(`Categorical "${prof.name}": imputed ${colCount} cell(s) using train mode = "${fillVal}".`);
        fittedParams.push({ column: prof.name, action: 'Impute (mode)', learnedOnTrain: `"${fillVal}"` });
      }
    }
  });

  if (trainImputed === 0 && testImputed === 0 && log.length === 0) {
    log.push('No missing values needed imputation across Train or Test.');
  }

  // Outlier handling: learn fences/means/shifts strictly from trainProfiles (never clip target column unexpectedly if classification, and keep target intact unless numeric feature)
  if (options.outlierStrategy !== 'none') {
    const featureNumProfs = trainProfiles.filter((p) => p.type === 'numeric' && p.name !== targetCol && !p.isIdentifier);
    if (options.outlierStrategy === 'cap-iqr') {
      let cappedTr = 0;
      let cappedTe = 0;
      featureNumProfs.filter((p) => (p.iqr ?? 0) > 0).forEach((p) => {
        const low = p.lowFence ?? (p.q1 ?? 0) - 1.5 * (p.iqr ?? 0);
        const high = p.highFence ?? (p.q3 ?? 0) + 1.5 * (p.iqr ?? 0);
        fittedParams.push({
          column: p.name,
          action: 'IQR Winsorize',
          learnedOnTrain: `[${low.toFixed(2)}, ${high.toFixed(2)}]`,
        });
        const applyCap = (rows: DataRow[], isTrain: boolean) => {
          rows.forEach((r) => {
            const val = Number(r[p.name]);
            if (Number.isFinite(val)) {
              if (val < low) {
                r[p.name] = Number(low.toFixed(4));
                if (isTrain) cappedTr++;
                else cappedTe++;
              } else if (val > high) {
                r[p.name] = Number(high.toFixed(4));
                if (isTrain) cappedTr++;
                else cappedTe++;
              }
            }
          });
        };
        applyCap(trainWork, true);
        applyCap(testWork, false);
      });
      log.push(`IQR Capping (fences learned on Train only): capped ${cappedTr} train & ${cappedTe} test cell(s).`);
    } else if (options.outlierStrategy === 'remove-iqr') {
      const bounds = featureNumProfs
        .filter((p) => (p.iqr ?? 0) > 0)
        .map((p) => ({ name: p.name, low: p.lowFence ?? 0, high: p.highFence ?? 0 }));
      const bTr = trainWork.length;
      trainWork = trainWork.filter((r) =>
        bounds.every((b) => {
          const val = Number(r[b.name]);
          return !Number.isFinite(val) || (val >= b.low && val <= b.high);
        }),
      );
      log.push(`IQR Row Removal (train-only outlier filter): removed ${bTr - trainWork.length} train outlier row(s) while preserving held-out Test distribution.`);
    } else if (options.outlierStrategy === 'cap-zscore') {
      let cappedTr = 0;
      let cappedTe = 0;
      featureNumProfs.filter((p) => (p.std ?? 0) > 1e-9).forEach((p) => {
        const mean = p.mean ?? 0;
        const std = p.std ?? 1;
        const low = mean - 2.5 * std;
        const high = mean + 2.5 * std;
        fittedParams.push({
          column: p.name,
          action: 'Z-Score Cap (|z|≤2.5)',
          learnedOnTrain: `[${low.toFixed(2)}, ${high.toFixed(2)}]`,
        });
        [trainWork, testWork].forEach((arr, idx) => {
          arr.forEach((r) => {
            const val = Number(r[p.name]);
            if (Number.isFinite(val)) {
              if (val < low) {
                r[p.name] = Number(low.toFixed(4));
                if (idx === 0) cappedTr++;
                else cappedTe++;
              } else if (val > high) {
                r[p.name] = Number(high.toFixed(4));
                if (idx === 0) cappedTr++;
                else cappedTe++;
              }
            }
          });
        });
      });
      log.push(`Z-Score Capping (μ, σ learned on Train only): capped ${cappedTr} train & ${cappedTe} test cell(s).`);
    } else if (options.outlierStrategy === 'remove-zscore') {
      const stats = featureNumProfs.filter((p) => (p.std ?? 0) > 1e-9);
      const bTr = trainWork.length;
      trainWork = trainWork.filter((r) =>
        stats.every((p) => {
          const val = Number(r[p.name]);
          return !Number.isFinite(val) || Math.abs((val - (p.mean ?? 0)) / (p.std ?? 1)) <= 2.5;
        }),
      );
      log.push(`Z-Score Row Removal (train-only filter): removed ${bTr - trainWork.length} train row(s).`);
    } else if (options.outlierStrategy === 'log1p-outliers') {
      const affected = featureNumProfs.filter((p) => (p.outlierCount ?? 0) > 0 || (p.zOutlierCount ?? 0) > 0);
      affected.forEach((p) => {
        const minVal = p.min ?? 0;
        const shift = minVal < 0 ? Math.abs(minVal) : 0;
        fittedParams.push({
          column: p.name,
          action: 'log1p(x + shift)',
          learnedOnTrain: `shift = ${shift.toFixed(2)}`,
        });
        [trainWork, testWork].forEach((arr) => {
          arr.forEach((r) => {
            const val = Number(r[p.name]);
            if (Number.isFinite(val)) {
              r[p.name] = Number(Math.log1p(Math.max(0, val + shift)).toFixed(4));
            }
          });
        });
      });
      log.push(
        affected.length > 0
          ? `Log1p Compression (train shift): transformed ${affected.length} skewed feature(s) consistently on Train & Test.`
          : 'Log1p Compression: no predictor columns had flagged outliers.',
      );
    }
  }

  return { trainRows: trainWork, testRows: testWork, log, fittedParams };
}

// Legacy helper kept for isolated Stage 4 quick preview (explicitly labeled)
export function cleanDataset(
  headers: string[],
  rows: DataRow[],
  profiles: ColumnProfile[],
  options: CleaningOptions,
): { cleanedRows: DataRow[]; log: string[] } {
  const pre = applyPreSplitRowDeduplication(headers, rows, options);
  const res = fitCleanOnTrainAndTransform(headers, pre.rows, [], options);
  return { cleanedRows: res.trainRows, log: [...pre.log, ...res.log] };
}

export interface EngineeredFeature {
  id: string;
  name: string;
  kind: 'ratio' | 'product' | 'difference' | 'log1p' | 'poly2' | 'binning';
  colA: string;
  colB?: string;
  bins?: number;
}

export function applyFeatureEngineering(rows: DataRow[], specs: EngineeredFeature[]): { headersAdded: string[]; rows: DataRow[] } {
  if (specs.length === 0) return { headersAdded: [], rows };
  const headersAdded = specs.map((s) => s.name);

  // Precompute bin edges safely if any binning spec exists
  const binEdgesMap: Record<string, number[]> = {};
  specs.forEach((sp) => {
    if (sp.kind === 'binning') {
      const k = Math.max(2, Math.min(8, sp.bins ?? 4));
      const sorted = rows
        .map((r) => Number(r[sp.colA]))
        .filter((v) => Number.isFinite(v))
        .sort((a, b) => a - b);
      if (sorted.length >= k) {
        const edges: number[] = [];
        for (let b = 1; b < k; b++) {
          edges.push(sorted[Math.floor((b * sorted.length) / k)]);
        }
        binEdgesMap[sp.name] = edges;
      }
    }
  });

  const newRows = rows.map((r) => {
    const copy = { ...r };
    specs.forEach((sp) => {
      const a = Number(copy[sp.colA]);
      const b = sp.colB ? Number(copy[sp.colB]) : 0;
      if (!Number.isFinite(a)) {
        copy[sp.name] = null;
        return;
      }
      if (sp.kind === 'ratio') {
        copy[sp.name] = Number((a / (Math.abs(b) < 1e-6 ? 1 : b)).toFixed(4));
      } else if (sp.kind === 'product') {
        copy[sp.name] = Number((a * b).toFixed(4));
      } else if (sp.kind === 'difference') {
        copy[sp.name] = Number((a - b).toFixed(4));
      } else if (sp.kind === 'log1p') {
        copy[sp.name] = Number(Math.log1p(Math.max(0, a)).toFixed(4));
      } else if (sp.kind === 'poly2') {
        copy[sp.name] = Number((a * a).toFixed(4));
      } else if (sp.kind === 'binning') {
        const edges = binEdgesMap[sp.name] ?? [];
        let binIdx = 0;
        while (binIdx < edges.length && a > edges[binIdx]) binIdx++;
        copy[sp.name] = binIdx;
      }
    });
    return copy;
  });
  return { headersAdded, rows: newRows };
}

// Leakage-free Train-fitted Feature Engineering (e.g., quantile binning edges learned on Train only)
export function fitFeatureEngineeringOnTrainAndTransform(
  trainRows: DataRow[],
  testRows: DataRow[],
  specs: EngineeredFeature[],
): { headersAdded: string[]; trainRows: DataRow[]; testRows: DataRow[] } {
  if (specs.length === 0) return { headersAdded: [], trainRows, testRows };
  const headersAdded = specs.map((s) => s.name);

  const binEdgesMap: Record<string, number[]> = {};
  specs.forEach((sp) => {
    if (sp.kind === 'binning') {
      const k = Math.max(2, Math.min(8, sp.bins ?? 4));
      const sorted = trainRows
        .map((r) => Number(r[sp.colA]))
        .filter((v) => Number.isFinite(v))
        .sort((a, b) => a - b);
      if (sorted.length >= k) {
        const edges: number[] = [];
        for (let b = 1; b < k; b++) {
          edges.push(sorted[Math.floor((b * sorted.length) / k)]);
        }
        binEdgesMap[sp.name] = edges;
      }
    }
  });

  const transformSet = (rows: DataRow[]) =>
    rows.map((r) => {
      const copy = { ...r };
      specs.forEach((sp) => {
        const a = Number(copy[sp.colA]);
        const b = sp.colB ? Number(copy[sp.colB]) : 0;
        if (!Number.isFinite(a)) {
          copy[sp.name] = null;
          return;
        }
        if (sp.kind === 'ratio') copy[sp.name] = Number((a / (Math.abs(b) < 1e-6 ? 1 : b)).toFixed(4));
        else if (sp.kind === 'product') copy[sp.name] = Number((a * b).toFixed(4));
        else if (sp.kind === 'difference') copy[sp.name] = Number((a - b).toFixed(4));
        else if (sp.kind === 'log1p') copy[sp.name] = Number(Math.log1p(Math.max(0, a)).toFixed(4));
        else if (sp.kind === 'poly2') copy[sp.name] = Number((a * a).toFixed(4));
        else if (sp.kind === 'binning') {
          const edges = binEdgesMap[sp.name] ?? [];
          let binIdx = 0;
          while (binIdx < edges.length && a > edges[binIdx]) binIdx++;
          copy[sp.name] = binIdx;
        }
      });
      return copy;
    });

  return { headersAdded, trainRows: transformSet(trainRows), testRows: transformSet(testRows) };
}

export type CorrelationMethod = 'pearson' | 'spearman' | 'kendall';

function rankArray(vals: number[]): number[] {
  const indexed = vals.map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
  const ranks = Array(vals.length).fill(0);
  let i = 0;
  while (i < indexed.length) {
    let j = i;
    while (j + 1 < indexed.length && indexed[j + 1].v === indexed[i].v) j++;
    const avgRank = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) ranks[indexed[k].i] = avgRank;
    i = j + 1;
  }
  return ranks;
}

export function pearsonVectors(xi: number[], xj: number[]): number {
  const n = xi.length;
  if (n < 2) return 0;
  const mi = xi.reduce((a, b) => a + b, 0) / n;
  const mj = xj.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let di = 0;
  let dj = 0;
  for (let r = 0; r < n; r++) {
    const a = xi[r] - mi;
    const b = xj[r] - mj;
    num += a * b;
    di += a * a;
    dj += b * b;
  }
  const denom = Math.sqrt(di * dj);
  return denom > 0 ? num / denom : 0;
}

function kendallTauB(xi: number[], xj: number[]): number {
  const n = xi.length;
  if (n < 2) return 0;
  let concordant = 0;
  let discordant = 0;
  let tiesX = 0;
  let tiesY = 0;
  for (let a = 0; a < n; a++) {
    for (let b = a + 1; b < n; b++) {
      const dx = xi[a] - xi[b];
      const dy = xj[a] - xj[b];
      if (dx === 0 && dy === 0) continue;
      if (dx === 0) tiesX++;
      else if (dy === 0) tiesY++;
      else if (dx * dy > 0) concordant++;
      else discordant++;
    }
  }
  const denom = Math.sqrt((concordant + discordant + tiesX) * (concordant + discordant + tiesY));
  return denom > 0 ? (concordant - discordant) / denom : 0;
}

export function computeCorrelationMatrix(
  numericCols: string[],
  rows: DataRow[],
  method: CorrelationMethod = 'pearson',
): number[][] {
  const k = numericCols.length;
  const mat: number[][] = Array.from({ length: k }, () => Array(k).fill(1));
  const colsData = numericCols.map((col) =>
    rows.map((r) => {
      const n = Number(r[col]);
      return Number.isFinite(n) ? n : 0;
    }),
  );
  const transformed = method === 'spearman' ? colsData.map((col) => rankArray(col)) : colsData;

  for (let i = 0; i < k; i++) {
    for (let j = i + 1; j < k; j++) {
      const corr =
        method === 'kendall'
          ? kendallTauB(colsData[i], colsData[j])
          : pearsonVectors(transformed[i], transformed[j]);
      mat[i][j] = Number(corr.toFixed(3));
      mat[j][i] = mat[i][j];
    }
  }
  return mat;
}

export interface BoxPlotStats {
  column: string;
  count: number;
  min: number;
  q1: number;
  median: number;
  q3: number;
  max: number;
  iqr: number;
  lowFence: number;
  highFence: number;
  whiskerLow: number;
  whiskerHigh: number;
  outliers: number[];
  kdeCurve: { x: number; density: number }[];
}

export function computeKDECurve(vals: number[], points = 40): { x: number; density: number }[] {
  const n = vals.length;
  if (n < 2) return [];
  const min = Math.min(...vals);
  const max = Math.max(...vals);
  const mean = vals.reduce((a, b) => a + b, 0) / n;
  const std = Math.sqrt(vals.reduce((s, v) => s + (v - mean) ** 2, 0) / Math.max(1, n - 1));
  const span = max - min;
  const bandwidth = Math.max(span * 0.06, 1.06 * (std || 1) * Math.pow(n, -0.2), 1e-4);
  const pad = bandwidth * 1.5;
  const xStart = min - pad;
  const xEnd = max + pad;
  const step = (xEnd - xStart) / Math.max(1, points - 1);
  const norm = 1 / (n * bandwidth * Math.sqrt(2 * Math.PI));

  const curve: { x: number; density: number }[] = [];
  for (let i = 0; i < points; i++) {
    const x = xStart + i * step;
    let sum = 0;
    for (let j = 0; j < n; j++) {
      const z = (x - vals[j]) / bandwidth;
      sum += Math.exp(-0.5 * z * z);
    }
    curve.push({ x, density: norm * sum });
  }
  return curve;
}

export function computeBoxPlotStats(column: string, rows: DataRow[]): BoxPlotStats | null {
  const vals = rows
    .map((r) => (isMissingCell(r[column]) ? NaN : Number(r[column])))
    .filter((v) => Number.isFinite(v))
    .sort((a, b) => a - b);
  if (vals.length < 3) return null;
  const q1 = vals[Math.floor((vals.length - 1) * 0.25)];
  const median = vals[Math.floor((vals.length - 1) * 0.5)];
  const q3 = vals[Math.floor((vals.length - 1) * 0.75)];
  const iqr = q3 - q1;
  const lowFence = q1 - 1.5 * iqr;
  const highFence = q3 + 1.5 * iqr;
  const inside = vals.filter((v) => v >= lowFence && v <= highFence);
  const outliers = iqr > 0 ? vals.filter((v) => v < lowFence || v > highFence) : [];
  return {
    column,
    count: vals.length,
    min: vals[0],
    q1,
    median,
    q3,
    max: vals[vals.length - 1],
    iqr,
    lowFence,
    highFence,
    whiskerLow: inside[0] ?? q1,
    whiskerHigh: inside[inside.length - 1] ?? q3,
    outliers,
    kdeCurve: computeKDECurve(vals, 36),
  };
}

export interface TargetBinningConfig {
  sourceCol: string;
  threshold: number;
  positiveLabel: string;
  negativeLabel: string;
  derivedCol: string;
}

export function applyConfirmedTargetBinning(
  rows: DataRow[],
  config: TargetBinningConfig,
): DataRow[] {
  return rows.map((r) => {
    const val = Number(r[config.sourceCol]);
    const label = Number.isFinite(val)
      ? val >= config.threshold
        ? config.positiveLabel
        : config.negativeLabel
      : config.negativeLabel;
    return {
      ...r,
      [config.derivedCol]: label,
    };
  });
}

// Leakage-safe Train-Test Split (reproducible seeded shuffle)
export function splitTrainTest(
  rows: DataRow[],
  testRatio: number,
  stratifyCol?: string | null,
  randomState = 42,
): { trainRows: DataRow[]; testRows: DataRow[] } {
  if (rows.length < 3) {
    return { trainRows: [...rows], testRows: [] };
  }
  const indexed = rows.map((r, i) => ({ r, i }));
  let seed = Math.abs(Math.floor(randomState)) || 42;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };

  if (stratifyCol) {
    const groups: Record<string, DataRow[]> = {};
    rows.forEach((r) => {
      const k = String(r[stratifyCol] ?? '');
      if (!groups[k]) groups[k] = [];
      groups[k].push(r);
    });
    const trainRows: DataRow[] = [];
    const testRows: DataRow[] = [];
    Object.keys(groups)
      .sort()
      .forEach((grpKey) => {
        const copy = [...groups[grpKey]];
        for (let i = copy.length - 1; i > 0; i--) {
          const j = Math.floor(rand() * (i + 1));
          [copy[i], copy[j]] = [copy[j], copy[i]];
        }
        const nTest = copy.length >= 2 ? Math.max(1, Math.min(copy.length - 1, Math.round(copy.length * testRatio))) : 0;
        testRows.push(...copy.slice(0, nTest));
        trainRows.push(...copy.slice(nTest));
      });
    return { trainRows, testRows };
  }

  for (let i = indexed.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [indexed[i], indexed[j]] = [indexed[j], indexed[i]];
  }
  const nTest = Math.max(1, Math.min(indexed.length - 2, Math.round(indexed.length * testRatio)));
  return {
    testRows: indexed.slice(0, nTest).map((x) => x.r),
    trainRows: indexed.slice(nTest).map((x) => x.r),
  };
}

// Leakage-Safe Encoding & Scaling (Fit strictly on Train, Transform Train & Test)
export type ScalingMethod = 'none' | 'standard' | 'minmax' | 'robust';
export type EncodingMethod = 'onehot' | 'label';

export interface TransformedMatrices {
  featureNames: string[];
  XTrain: number[][];
  XTest: number[][];
  scalingSummary: { feature: string; param1Label: string; param1: number; param2Label: string; param2: number }[];
  encodingNotes: string[];
}

export function fitTransformFeatures(
  trainRows: DataRow[],
  testRows: DataRow[],
  selectedFeatureCols: string[],
  profiles: ColumnProfile[],
  encodingMethod: EncodingMethod,
  scalingMethod: ScalingMethod,
): TransformedMatrices {
  const encodingNotes: string[] = [];
  const featureNames: string[] = [];

  const trainCols: number[][] = [];
  const testCols: number[][] = [];

  selectedFeatureCols.forEach((col) => {
    const prof = profiles.find((p) => p.name === col);
    if (prof?.isEmpty) return;
    const isNum = prof?.type === 'numeric';

    if (isNum) {
      // Safe train-only fallback median if any missing/unparsed entry persists
      const trainNums = trainRows
        .map((r) => (isMissingCell(r[col]) ? NaN : Number(r[col])))
        .filter((v) => Number.isFinite(v))
        .sort((a, b) => a - b);
      const fallbackMed = trainNums.length > 0 ? trainNums[Math.floor(trainNums.length / 2)] : 0;

      featureNames.push(col);
      trainCols.push(
        trainRows.map((r) => {
          const n = isMissingCell(r[col]) ? NaN : Number(r[col]);
          return Number.isFinite(n) ? n : fallbackMed;
        }),
      );
      testCols.push(
        testRows.map((r) => {
          const n = isMissingCell(r[col]) ? NaN : Number(r[col]);
          return Number.isFinite(n) ? n : fallbackMed;
        }),
      );
    } else {
      const trainCats = Array.from(new Set(trainRows.map((r) => (isMissingCell(r[col]) ? 'Missing' : String(r[col]))))).sort();
      if (encodingMethod === 'label' || trainCats.length <= 2) {
        const map: Record<string, number> = {};
        trainCats.forEach((c, idx) => (map[c] = idx));
        featureNames.push(`${col}_encoded`);
        trainCols.push(trainRows.map((r) => map[isMissingCell(r[col]) ? 'Missing' : String(r[col])] ?? 0));
        testCols.push(testRows.map((r) => map[isMissingCell(r[col]) ? 'Missing' : String(r[col])] ?? -1));
        encodingNotes.push(`"${col}": mapped ${trainCats.length} categories (${trainCats.slice(0, 5).map((c, i) => `${c}→${i}`).join(', ')}${trainCats.length > 5 ? ', …' : ''}) learned from Train only.`);
      } else {
        const maxCategories = 10;
        const activeCats = trainCats.slice(0, maxCategories);
        activeCats.forEach((cat) => {
          featureNames.push(`${col}_${cat}`);
          trainCols.push(trainRows.map((r) => ((isMissingCell(r[col]) ? 'Missing' : String(r[col])) === cat ? 1 : 0)));
          testCols.push(testRows.map((r) => ((isMissingCell(r[col]) ? 'Missing' : String(r[col])) === cat ? 1 : 0)));
        });
        encodingNotes.push(
          `"${col}": One-Hot Encoded into ${activeCats.length} binary indicator column(s)${trainCats.length > maxCategories ? ` (top ${maxCategories} of ${trainCats.length} train categories)` : ''} learned from Train only.`,
        );
      }
    }
  });

  const nTrain = trainRows.length;
  const nTest = testRows.length;
  const numFeat = featureNames.length;

  const scalingSummary: TransformedMatrices['scalingSummary'] = [];
  const scaledTrainCols: number[][] = [];
  const scaledTestCols: number[][] = [];

  for (let j = 0; j < numFeat; j++) {
    const tr = trainCols[j];
    const te = testCols[j];

    if (scalingMethod === 'none') {
      scaledTrainCols.push(tr);
      scaledTestCols.push(te);
      continue;
    }

    if (scalingMethod === 'standard') {
      const mean = tr.reduce((a, b) => a + b, 0) / (tr.length || 1);
      const std = Math.sqrt(tr.reduce((s, v) => s + (v - mean) ** 2, 0) / Math.max(1, tr.length)) || 1;
      scaledTrainCols.push(tr.map((v) => (v - mean) / std));
      scaledTestCols.push(te.map((v) => (v - mean) / std));
      scalingSummary.push({ feature: featureNames[j], param1Label: 'Train Mean', param1: mean, param2Label: 'Train Std', param2: std });
    } else if (scalingMethod === 'minmax') {
      const min = Math.min(...tr);
      const max = Math.max(...tr);
      const range = max - min || 1;
      scaledTrainCols.push(tr.map((v) => (v - min) / range));
      scaledTestCols.push(te.map((v) => (v - min) / range));
      scalingSummary.push({ feature: featureNames[j], param1Label: 'Train Min', param1: min, param2Label: 'Train Max', param2: max });
    } else {
      const sorted = [...tr].sort((a, b) => a - b);
      const med = sorted[Math.floor(sorted.length / 2)] ?? 0;
      const q1 = sorted[Math.floor((sorted.length - 1) * 0.25)] ?? 0;
      const q3 = sorted[Math.floor((sorted.length - 1) * 0.75)] ?? 0;
      const iqr = q3 - q1 || 1;
      scaledTrainCols.push(tr.map((v) => (v - med) / iqr));
      scaledTestCols.push(te.map((v) => (v - med) / iqr));
      scalingSummary.push({ feature: featureNames[j], param1Label: 'Train Median', param1: med, param2Label: 'Train IQR', param2: iqr });
    }
  }

  const XTrain = Array.from({ length: nTrain }, (_, i) => scaledTrainCols.map((col) => Number((col[i] ?? 0).toFixed(5))));
  const XTest = Array.from({ length: nTest }, (_, i) => scaledTestCols.map((col) => Number((col[i] ?? 0).toFixed(5))));

  return { featureNames, XTrain, XTest, scalingSummary, encodingNotes };
}

// ==================== TRAIN-ONLY FEATURE SELECTION ENGINE (PART 4) ====================
export type FeatureSelectionMethod = 'correlation' | 'variance' | 'anova' | 'chi2' | 'rfe' | 'lasso';

export interface FeatureSelectionScore {
  feature: string;
  score: number;
  secondaryNote: string;
  selected: boolean;
}

export interface FeatureSelectionResult {
  method: FeatureSelectionMethod;
  valid: boolean;
  validationMessage: string;
  beforeCount: number;
  afterCount: number;
  scores: FeatureSelectionScore[];
  recommendedCols: string[];
}

export function evaluateFeatureSelectionOnTrain(
  method: FeatureSelectionMethod,
  candidateCols: string[],
  trainRows: DataRow[],
  targetCol: string | null,
  profiles: ColumnProfile[],
  topK: number,
  varianceThreshold = 0.01,
): FeatureSelectionResult {
  const validCandidates = candidateCols.filter((c) => {
    const p = profiles.find((x) => x.name === c);
    return p && p.type === 'numeric' && !p.isEmpty && !p.isConstant;
  });

  if (validCandidates.length === 0 || trainRows.length < 4) {
    return {
      method,
      valid: false,
      validationMessage: 'Feature selection requires at least 1 numeric non-constant feature and 4 training rows.',
      beforeCount: candidateCols.length,
      afterCount: candidateCols.length,
      scores: [],
      recommendedCols: candidateCols,
    };
  }

  const kEff = Math.max(1, Math.min(topK, validCandidates.length));
  const rawCols = validCandidates.map((col) =>
    trainRows.map((r) => {
      const n = Number(r[col]);
      return Number.isFinite(n) ? n : 0;
    }),
  );

  // Target encoding (for supervised selection)
  const targetProf = targetCol ? profiles.find((p) => p.name === targetCol) : undefined;
  const isClsTarget = Boolean(targetProf && (targetProf.type !== 'numeric' || targetProf.uniqueCount <= 10));
  const yNum = targetCol
    ? trainRows.map((r) => {
        if (isClsTarget) {
          const cats = Array.from(new Set(trainRows.map((x) => String(x[targetCol] ?? '')))).sort();
          return cats.indexOf(String(r[targetCol] ?? ''));
        }
        const n = Number(r[targetCol]);
        return Number.isFinite(n) ? n : 0;
      })
    : [];

  if (method === 'variance') {
    const items = validCandidates.map((col, j) => {
      const v = rawCols[j];
      const m = v.reduce((a, b) => a + b, 0) / v.length;
      const variance = v.reduce((s, x) => s + (x - m) ** 2, 0) / Math.max(1, v.length - 1);
      return {
        feature: col,
        score: variance,
        secondaryNote: variance >= varianceThreshold ? `Passes var ≥ ${varianceThreshold}` : `Below var < ${varianceThreshold}`,
        selected: variance >= varianceThreshold,
      };
    });
    items.sort((a, b) => b.score - a.score);
    const kept = items.filter((i) => i.selected).map((i) => i.feature);
    const finalKept = kept.length > 0 ? kept : [items[0].feature];
    return {
      method,
      valid: true,
      validationMessage: `Variance Threshold (≥ ${varianceThreshold}) evaluated strictly on Train split (${trainRows.length} rows).`,
      beforeCount: validCandidates.length,
      afterCount: finalKept.length,
      scores: items.map((x) => ({ ...x, selected: finalKept.includes(x.feature) })),
      recommendedCols: finalKept,
    };
  }

  if (!targetCol) {
    return {
      method,
      valid: false,
      validationMessage: `"${method.toUpperCase()}" requires a Target Column (y) selected in Stage 6. Use Variance Threshold for unsupervised datasets.`,
      beforeCount: validCandidates.length,
      afterCount: validCandidates.length,
      scores: [],
      recommendedCols: validCandidates,
    };
  }

  if (method === 'correlation') {
    const items = validCandidates.map((col, j) => {
      const r = Math.abs(pearsonVectors(rawCols[j], yNum));
      return {
        feature: col,
        score: r,
        secondaryNote: `|r| = ${r.toFixed(4)} with ${targetCol}`,
        selected: false,
      };
    }).sort((a, b) => b.score - a.score);
    items.forEach((it, idx) => (it.selected = idx < kEff));
    return {
      method,
      valid: true,
      validationMessage: `Top-${kEff} Pearson |r| features ranked strictly on Train split.`,
      beforeCount: validCandidates.length,
      afterCount: kEff,
      scores: items,
      recommendedCols: items.filter((x) => x.selected).map((x) => x.feature),
    };
  }

  if (method === 'anova') {
    const yLabels = trainRows.map((r) => String(r[targetCol] ?? ''));
    const classes = isClsTarget ? Array.from(new Set(yLabels)) : [];
    const items = validCandidates.map((col, j) => {
      const x = rawCols[j];
      const n = x.length;
      if (isClsTarget && classes.length >= 2 && n > classes.length) {
        const overallMean = x.reduce((a, b) => a + b, 0) / n;
        let ssBetween = 0;
        let ssWithin = 0;
        classes.forEach((c) => {
          const grp = x.filter((_, i) => yLabels[i] === c);
          if (grp.length === 0) return;
          const gm = grp.reduce((a, b) => a + b, 0) / grp.length;
          ssBetween += grp.length * (gm - overallMean) ** 2;
          ssWithin += grp.reduce((s, v) => s + (v - gm) ** 2, 0);
        });
        const msBetween = ssBetween / Math.max(1, classes.length - 1);
        const msWithin = ssWithin / Math.max(1, n - classes.length);
        const fStat = msWithin > 1e-10 ? msBetween / msWithin : msBetween > 0 ? 999 : 0;
        return {
          feature: col,
          score: fStat,
          secondaryNote: `ANOVA F = ${fStat.toFixed(2)} across ${classes.length} classes`,
          selected: false,
        };
      }
      // Regression F-test: F = (r^2 / 1) / ((1 - r^2) / (n - 2))
      const r = pearsonVectors(x, yNum);
      const r2 = Math.min(0.9999, r * r);
      const fStat = (r2 * Math.max(1, n - 2)) / Math.max(1e-6, 1 - r2);
      return {
        feature: col,
        score: fStat,
        secondaryNote: `F-regression = ${fStat.toFixed(2)} (r²=${r2.toFixed(3)})`,
        selected: false,
      };
    }).sort((a, b) => b.score - a.score);
    items.forEach((it, idx) => (it.selected = idx < kEff));
    return {
      method,
      valid: true,
      validationMessage: `ANOVA F-Test ranked ${validCandidates.length} predictors strictly on Train split.`,
      beforeCount: validCandidates.length,
      afterCount: kEff,
      scores: items,
      recommendedCols: items.filter((x) => x.selected).map((x) => x.feature),
    };
  }

  if (method === 'chi2') {
    if (!isClsTarget) {
      return {
        method,
        valid: false,
        validationMessage: `Chi-Square (χ²) requires a discrete classification target y, whereas "${targetCol}" is continuous regression. Use ANOVA F-test or Correlation instead.`,
        beforeCount: validCandidates.length,
        afterCount: validCandidates.length,
        scores: [],
        recommendedCols: validCandidates,
      };
    }
    const hasNegatives = rawCols.some((colVals) => colVals.some((v) => v < 0));
    if (hasNegatives) {
      return {
        method,
        valid: false,
        validationMessage: 'Chi-Square (χ²) requires strictly non-negative feature values (≥ 0). Negative values detected — apply MinMaxScaler or choose ANOVA F-test.',
        beforeCount: validCandidates.length,
        afterCount: validCandidates.length,
        scores: [],
        recommendedCols: validCandidates,
      };
    }
    const yLabels = trainRows.map((r) => String(r[targetCol] ?? ''));
    const classes = Array.from(new Set(yLabels));
    const items = validCandidates.map((col, j) => {
      const x = rawCols[j];
      const totalSum = x.reduce((a, b) => a + b, 0) || 1;
      let chi2 = 0;
      classes.forEach((c) => {
        const idxClass = yLabels.map((l, i) => (l === c ? i : -1)).filter((i) => i >= 0);
        const classProp = idxClass.length / yLabels.length;
        const observed = idxClass.reduce((s, i) => s + x[i], 0);
        const expected = totalSum * classProp;
        if (expected > 1e-9) chi2 += ((observed - expected) ** 2) / expected;
      });
      return {
        feature: col,
        score: chi2,
        secondaryNote: `χ² = ${chi2.toFixed(2)} (non-negative feature sum test)`,
        selected: false,
      };
    }).sort((a, b) => b.score - a.score);
    items.forEach((it, idx) => (it.selected = idx < kEff));
    return {
      method,
      valid: true,
      validationMessage: `Chi-Square (χ²) evaluated non-negative features strictly on Train split.`,
      beforeCount: validCandidates.length,
      afterCount: kEff,
      scores: items,
      recommendedCols: items.filter((x) => x.selected).map((x) => x.feature),
    };
  }

  // Standardized train matrix for RFE & Lasso coordinate descent
  const n = trainRows.length;
  const stdCols = rawCols.map((col) => {
    const m = col.reduce((a, b) => a + b, 0) / n;
    const s = Math.sqrt(col.reduce((acc, v) => acc + (v - m) ** 2, 0) / Math.max(1, n)) || 1;
    return col.map((v) => (v - m) / s);
  });
  const meanY = yNum.reduce((a, b) => a + b, 0) / n;
  const yc = yNum.map((v) => v - meanY);

  if (method === 'lasso') {
    const d = validCandidates.length;
    const w = Array(d).fill(0);
    const alpha = 0.08;
    const colSq = stdCols.map((c) => c.reduce((s, v) => s + v * v, 0) + 1e-8);
    for (let it = 0; it < 60; it++) {
      for (let j = 0; j < d; j++) {
        let rho = 0;
        for (let i = 0; i < n; i++) {
          let predOther = 0;
          for (let k = 0; k < d; k++) if (k !== j) predOther += stdCols[k][i] * w[k];
          rho += stdCols[j][i] * (yc[i] - predOther);
        }
        const th = n * alpha;
        if (rho < -th) w[j] = (rho + th) / colSq[j];
        else if (rho > th) w[j] = (rho - th) / colSq[j];
        else w[j] = 0;
      }
    }
    const items = validCandidates
      .map((col, j) => ({
        feature: col,
        score: Math.abs(w[j]),
        secondaryNote: Math.abs(w[j]) < 1e-4 ? 'Shrunk to 0 by L1 penalty' : `L1 |w| = ${Math.abs(w[j]).toFixed(4)}`,
        selected: false,
      }))
      .sort((a, b) => b.score - a.score);
    items.forEach((it, idx) => (it.selected = idx < kEff && it.score > 1e-5));
    if (items.every((x) => !x.selected) && items.length > 0) items[0].selected = true;
    const kept = items.filter((x) => x.selected).map((x) => x.feature);
    return {
      method,
      valid: true,
      validationMessage: `Lasso L1 Selection (α=0.08) zeroed weak weights strictly on standardized Train split.`,
      beforeCount: validCandidates.length,
      afterCount: kept.length,
      scores: items,
      recommendedCols: kept,
    };
  }

  // RFE (Recursive Feature Elimination via Ridge correlation-adjusted standardized weight pruning)
  let remaining = validCandidates.map((col, idx) => ({ col, idx }));
  const eliminationRank: Record<string, number> = {};
  const scoresMap: Record<string, number> = {};
  let rank = validCandidates.length;

  while (remaining.length > 0) {
    // Fit Ridge weights w = (X^T X + λI)^-1 X^T y on remaining columns
    const m = remaining.length;
    const Xsub = Array.from({ length: n }, (_, i) => remaining.map((r) => stdCols[r.idx][i]));
    // Use closed-form gradient updates for fast, stable weight magnitudes
    const w = Array(m).fill(0);
    for (let ep = 0; ep < 35; ep++) {
      const grad = Array(m).fill(0);
      for (let i = 0; i < n; i++) {
        let p = 0;
        for (let j = 0; j < m; j++) p += w[j] * Xsub[i][j];
        const err = p - yc[i];
        for (let j = 0; j < m; j++) grad[j] += (2 / n) * err * Xsub[i][j];
      }
      for (let j = 0; j < m; j++) w[j] -= 0.08 * (grad[j] + 0.1 * w[j]);
    }
    let minIdx = 0;
    let minAbs = Infinity;
    w.forEach((val, j) => {
      const mag = Math.abs(val);
      if (mag < minAbs) {
        minAbs = mag;
        minIdx = j;
      }
      scoresMap[remaining[j].col] = Math.max(scoresMap[remaining[j].col] ?? 0, mag);
    });
    const pruned = remaining[minIdx];
    eliminationRank[pruned.col] = rank--;
    remaining = remaining.filter((_, j) => j !== minIdx);
  }

  const items = validCandidates
    .map((col) => ({
      feature: col,
      score: scoresMap[col] ?? 0,
      secondaryNote: `RFE Rank #${eliminationRank[col]} (|w|=${(scoresMap[col] ?? 0).toFixed(3)})`,
      selected: (eliminationRank[col] ?? 999) <= kEff,
    }))
    .sort((a, b) => (eliminationRank[a.feature] ?? 99) - (eliminationRank[b.feature] ?? 99));

  return {
    method,
    valid: true,
    validationMessage: `Recursive Feature Elimination (RFE) iteratively pruned lowest |w| features on Train split.`,
    beforeCount: validCandidates.length,
    afterCount: items.filter((x) => x.selected).length,
    scores: items,
    recommendedCols: items.filter((x) => x.selected).map((x) => x.feature),
  };
}

// Compatibility Evaluator
export interface TaskCompatibility {
  regression: { supported: boolean; reason: string };
  classification: { supported: boolean; reason: string };
  clustering: { supported: boolean; reason: string };
  associationRules: { supported: boolean; reason: string };
}

export function detectTaskCompatibility(
  targetCol: string | null,
  profiles: ColumnProfile[],
  featureCount: number,
): TaskCompatibility {
  const targetProf = profiles.find((p) => p.name === targetCol);

  const clustering =
    featureCount >= 2
      ? { supported: true, reason: `Supported using ${featureCount} numeric/encoded feature(s) without needing target labels.` }
      : { supported: false, reason: 'Clustering requires at least 2 numeric or encoded features.' };

  const associationRules = {
    supported: false,
    reason: 'Association Rule Learning (Apriori/FP-Growth) requires market-basket transaction lists (item sets per transaction) rather than standard continuous/tabular feature rows.',
  };

  if (!targetCol || !targetProf) {
    return {
      regression: { supported: false, reason: 'Select a continuous numeric target column to enable Regression.' },
      classification: { supported: false, reason: 'Select a categorical or discrete class target column (2–10 classes) to enable Classification.' },
      clustering,
      associationRules,
    };
  }

  const isDiscreteClass =
    targetProf.type === 'categorical' ||
    targetProf.type === 'boolean' ||
    (targetProf.type === 'numeric' && targetProf.uniqueCount >= 2 && targetProf.uniqueCount <= 8);

  return {
    regression:
      targetProf.type === 'numeric'
        ? { supported: true, reason: `Target "${targetCol}" is numeric (${targetProf.uniqueCount} unique values) — ideal for Regression.` }
        : { supported: false, reason: `Target "${targetCol}" is ${targetProf.type}. Regression requires a continuous numeric target.` },
    classification: isDiscreteClass
      ? { supported: true, reason: `Target "${targetCol}" has ${targetProf.uniqueCount} discrete classes — compatible with Classification.` }
      : {
          supported: false,
          reason: `Target "${targetCol}" has ${targetProf.uniqueCount} continuous numeric values. Forcing Classification onto continuous targets causes severe class fragmentation; use Regression or bin values explicitly.`,
        },
    clustering,
    associationRules,
  };
}

// Built-in Starter Datasets for immediate exploration (including real imperfections!)
export const STARTER_DATASETS: { id: string; title: string; subtitle: string; recommendedTarget: string | null; data: ParsedDataset }[] = [
  {
    id: 'house-prices',
    title: 'Housing Prices (Regression)',
    subtitle: '37 homes with Area, Bedrooms, Age, City_Tier, Price_Lakhs — includes 2 missing values, 1 duplicate & 1 outlier for cleaning practice',
    recommendedTarget: 'Price_Lakhs',
    data: {
      fileName: 'housing_prices_sample.csv',
      headers: ['Area_SqFt', 'Bedrooms', 'House_Age_Yrs', 'Distance_Metro_km', 'City_Tier', 'Price_Lakhs'],
      rows: [
        { Area_SqFt: 850, Bedrooms: 2, House_Age_Yrs: 12, Distance_Metro_km: 4.5, City_Tier: 'Tier2', Price_Lakhs: 42 },
        { Area_SqFt: 920, Bedrooms: 2, House_Age_Yrs: 8, Distance_Metro_km: 3.1, City_Tier: 'Tier2', Price_Lakhs: 49 },
        { Area_SqFt: 1100, Bedrooms: 3, House_Age_Yrs: 5, Distance_Metro_km: 2.0, City_Tier: 'Tier1', Price_Lakhs: 74 },
        { Area_SqFt: 1250, Bedrooms: 3, House_Age_Yrs: 10, Distance_Metro_km: 5.2, City_Tier: 'Tier1', Price_Lakhs: 71 },
        { Area_SqFt: 1400, Bedrooms: 3, House_Age_Yrs: 2, Distance_Metro_km: 1.4, City_Tier: 'Tier1', Price_Lakhs: 95 },
        { Area_SqFt: 720, Bedrooms: 1, House_Age_Yrs: 18, Distance_Metro_km: 7.0, City_Tier: 'Tier3', Price_Lakhs: 26 },
        { Area_SqFt: 1600, Bedrooms: 4, House_Age_Yrs: 4, Distance_Metro_km: 2.2, City_Tier: 'Tier1', Price_Lakhs: 108 },
        { Area_SqFt: 1050, Bedrooms: 2, House_Age_Yrs: null, Distance_Metro_km: 3.6, City_Tier: 'Tier2', Price_Lakhs: 56 },
        { Area_SqFt: 1320, Bedrooms: 3, House_Age_Yrs: 6, Distance_Metro_km: 2.8, City_Tier: 'Tier1', Price_Lakhs: 84 },
        { Area_SqFt: 1500, Bedrooms: 3, House_Age_Yrs: 3, Distance_Metro_km: 1.9, City_Tier: 'Tier1', Price_Lakhs: 99 },
        { Area_SqFt: 980, Bedrooms: 2, House_Age_Yrs: 14, Distance_Metro_km: 4.8, City_Tier: 'Tier2', Price_Lakhs: 46 },
        { Area_SqFt: 1750, Bedrooms: 4, House_Age_Yrs: 1, Distance_Metro_km: 1.2, City_Tier: 'Tier1', Price_Lakhs: 124 },
        { Area_SqFt: 800, Bedrooms: 2, House_Age_Yrs: 16, Distance_Metro_km: 6.1, City_Tier: 'Tier3', Price_Lakhs: 31 },
        { Area_SqFt: 1180, Bedrooms: 3, House_Age_Yrs: 7, Distance_Metro_km: 3.0, City_Tier: 'Tier2', Price_Lakhs: 65 },
        { Area_SqFt: 1450, Bedrooms: 3, House_Age_Yrs: 9, Distance_Metro_km: 4.0, City_Tier: 'Tier1', Price_Lakhs: 83 },
        { Area_SqFt: 650, Bedrooms: 1, House_Age_Yrs: 20, Distance_Metro_km: 8.4, City_Tier: 'Tier3', Price_Lakhs: 22 },
        { Area_SqFt: 1850, Bedrooms: 4, House_Age_Yrs: 2, Distance_Metro_km: 1.5, City_Tier: 'Tier1', Price_Lakhs: 132 },
        { Area_SqFt: 1220, Bedrooms: 3, House_Age_Yrs: 11, Distance_Metro_km: 3.9, City_Tier: 'Tier2', Price_Lakhs: 62 },
        { Area_SqFt: 1000, Bedrooms: 2, House_Age_Yrs: 6, Distance_Metro_km: 2.5, City_Tier: null, Price_Lakhs: 58 },
        { Area_SqFt: 1550, Bedrooms: 4, House_Age_Yrs: 5, Distance_Metro_km: 2.7, City_Tier: 'Tier1', Price_Lakhs: 102 },
        { Area_SqFt: 890, Bedrooms: 2, House_Age_Yrs: 10, Distance_Metro_km: 5.0, City_Tier: 'Tier2', Price_Lakhs: 44 },
        { Area_SqFt: 1360, Bedrooms: 3, House_Age_Yrs: 4, Distance_Metro_km: 2.1, City_Tier: 'Tier1', Price_Lakhs: 89 },
        { Area_SqFt: 1680, Bedrooms: 4, House_Age_Yrs: 3, Distance_Metro_km: 1.8, City_Tier: 'Tier1', Price_Lakhs: 116 },
        { Area_SqFt: 760, Bedrooms: 1, House_Age_Yrs: 15, Distance_Metro_km: 6.5, City_Tier: 'Tier3', Price_Lakhs: 29 },
        { Area_SqFt: 1140, Bedrooms: 3, House_Age_Yrs: 8, Distance_Metro_km: 3.3, City_Tier: 'Tier2', Price_Lakhs: 61 },
        { Area_SqFt: 1280, Bedrooms: 3, House_Age_Yrs: 5, Distance_Metro_km: 2.4, City_Tier: 'Tier1', Price_Lakhs: 82 },
        { Area_SqFt: 940, Bedrooms: 2, House_Age_Yrs: 9, Distance_Metro_km: 4.2, City_Tier: 'Tier2', Price_Lakhs: 48 },
        { Area_SqFt: 1480, Bedrooms: 3, House_Age_Yrs: 4, Distance_Metro_km: 2.0, City_Tier: 'Tier1', Price_Lakhs: 96 },
        { Area_SqFt: 850, Bedrooms: 2, House_Age_Yrs: 12, Distance_Metro_km: 4.5, City_Tier: 'Tier2', Price_Lakhs: 42 },
        { Area_SqFt: 1920, Bedrooms: 4, House_Age_Yrs: 2, Distance_Metro_km: 1.1, City_Tier: 'Tier1', Price_Lakhs: 138 },
        { Area_SqFt: 1020, Bedrooms: 2, House_Age_Yrs: 7, Distance_Metro_km: 3.4, City_Tier: 'Tier2', Price_Lakhs: 54 },
        { Area_SqFt: 1380, Bedrooms: 3, House_Age_Yrs: 6, Distance_Metro_km: 2.6, City_Tier: 'Tier1', Price_Lakhs: 86 },
        { Area_SqFt: 700, Bedrooms: 1, House_Age_Yrs: 17, Distance_Metro_km: 7.2, City_Tier: 'Tier3', Price_Lakhs: 25 },
        { Area_SqFt: 1620, Bedrooms: 4, House_Age_Yrs: 3, Distance_Metro_km: 1.7, City_Tier: 'Tier1', Price_Lakhs: 112 },
        { Area_SqFt: 1160, Bedrooms: 3, House_Age_Yrs: 9, Distance_Metro_km: 3.8, City_Tier: 'Tier2', Price_Lakhs: 60 },
        { Area_SqFt: 1420, Bedrooms: 3, House_Age_Yrs: 4, Distance_Metro_km: 2.2, City_Tier: 'Tier1', Price_Lakhs: 91 },
        { Area_SqFt: 3250, Bedrooms: 5, House_Age_Yrs: 1, Distance_Metro_km: 0.6, City_Tier: 'Tier1', Price_Lakhs: 290 },
      ],
    },
  },
  {
    id: 'student-placement',
    title: 'Student Placement (Classification)',
    subtitle: '36 students with CGPA, Coding_Score, Mock_Interviews, Internships, Branch, and Placed (Yes/No)',
    recommendedTarget: 'Placed',
    data: {
      fileName: 'student_placement_sample.csv',
      headers: ['CGPA', 'Coding_Score', 'Mock_Interviews', 'Internships', 'Branch', 'Placed'],
      rows: [
        { CGPA: 8.6, Coding_Score: 84, Mock_Interviews: 4, Internships: 2, Branch: 'CS', Placed: 'Yes' },
        { CGPA: 6.2, Coding_Score: 48, Mock_Interviews: 1, Internships: 0, Branch: 'ME', Placed: 'No' },
        { CGPA: 7.8, Coding_Score: 76, Mock_Interviews: 3, Internships: 1, Branch: 'IT', Placed: 'Yes' },
        { CGPA: 5.9, Coding_Score: 42, Mock_Interviews: 1, Internships: 0, Branch: 'CE', Placed: 'No' },
        { CGPA: 9.1, Coding_Score: 92, Mock_Interviews: 5, Internships: 2, Branch: 'CS', Placed: 'Yes' },
        { CGPA: 6.8, Coding_Score: 55, Mock_Interviews: 2, Internships: 0, Branch: 'ECE', Placed: 'No' },
        { CGPA: 8.1, Coding_Score: 79, Mock_Interviews: 3, Internships: 1, Branch: 'CS', Placed: 'Yes' },
        { CGPA: 7.1, Coding_Score: 60, Mock_Interviews: 2, Internships: 1, Branch: 'ECE', Placed: 'No' },
        { CGPA: 8.9, Coding_Score: 88, Mock_Interviews: 4, Internships: 2, Branch: 'IT', Placed: 'Yes' },
        { CGPA: 6.4, Coding_Score: 50, Mock_Interviews: 1, Internships: 0, Branch: 'ME', Placed: 'No' },
        { CGPA: 7.6, Coding_Score: null, Mock_Interviews: 3, Internships: 1, Branch: 'CS', Placed: 'Yes' },
        { CGPA: 6.0, Coding_Score: 45, Mock_Interviews: 0, Internships: 0, Branch: 'CE', Placed: 'No' },
        { CGPA: 8.4, Coding_Score: 81, Mock_Interviews: 4, Internships: 1, Branch: 'ECE', Placed: 'Yes' },
        { CGPA: 7.3, Coding_Score: 68, Mock_Interviews: 3, Internships: 1, Branch: 'IT', Placed: 'Yes' },
        { CGPA: 5.7, Coding_Score: 39, Mock_Interviews: 1, Internships: 0, Branch: 'ME', Placed: 'No' },
        { CGPA: 9.3, Coding_Score: 95, Mock_Interviews: 5, Internships: 3, Branch: 'CS', Placed: 'Yes' },
        { CGPA: 6.9, Coding_Score: 58, Mock_Interviews: 1, Internships: 0, Branch: 'ECE', Placed: 'No' },
        { CGPA: 7.9, Coding_Score: 74, Mock_Interviews: 3, Internships: 1, Branch: 'CS', Placed: 'Yes' },
        { CGPA: 6.5, Coding_Score: 52, Mock_Interviews: 2, Internships: 0, Branch: 'CE', Placed: 'No' },
        { CGPA: 8.7, Coding_Score: 85, Mock_Interviews: 4, Internships: 2, Branch: 'IT', Placed: 'Yes' },
        { CGPA: 7.0, Coding_Score: 62, Mock_Interviews: 2, Internships: 0, Branch: 'ME', Placed: 'No' },
        { CGPA: 8.2, Coding_Score: 80, Mock_Interviews: 3, Internships: 2, Branch: 'CS', Placed: 'Yes' },
        { CGPA: 6.1, Coding_Score: 47, Mock_Interviews: 1, Internships: 0, Branch: 'CE', Placed: 'No' },
        { CGPA: 7.5, Coding_Score: 71, Mock_Interviews: 3, Internships: 1, Branch: 'ECE', Placed: 'Yes' },
        { CGPA: 6.7, Coding_Score: 54, Mock_Interviews: 2, Internships: 0, Branch: 'ME', Placed: 'No' },
        { CGPA: 8.8, Coding_Score: 90, Mock_Interviews: 4, Internships: 2, Branch: 'CS', Placed: 'Yes' },
        { CGPA: 7.2, Coding_Score: 64, Mock_Interviews: 2, Internships: 1, Branch: 'IT', Placed: 'Yes' },
        { CGPA: 5.8, Coding_Score: 41, Mock_Interviews: 1, Internships: 0, Branch: 'CE', Placed: 'No' },
        { CGPA: 8.0, Coding_Score: 77, Mock_Interviews: 3, Internships: 1, Branch: 'ECE', Placed: 'Yes' },
        { CGPA: 6.6, Coding_Score: 51, Mock_Interviews: 1, Internships: 0, Branch: 'ME', Placed: 'No' },
        { CGPA: 8.5, Coding_Score: 83, Mock_Interviews: 4, Internships: 2, Branch: 'CS', Placed: 'Yes' },
        { CGPA: 7.4, Coding_Score: 66, Mock_Interviews: 2, Internships: 1, Branch: 'IT', Placed: 'Yes' },
        { CGPA: 6.3, Coding_Score: 49, Mock_Interviews: 1, Internships: 0, Branch: 'CE', Placed: 'No' },
        { CGPA: 9.0, Coding_Score: 91, Mock_Interviews: 5, Internships: 2, Branch: 'CS', Placed: 'Yes' },
        { CGPA: 6.9, Coding_Score: 57, Mock_Interviews: 1, Internships: 0, Branch: 'ECE', Placed: 'No' },
        { CGPA: 7.7, Coding_Score: 73, Mock_Interviews: 3, Internships: 1, Branch: 'IT', Placed: 'Yes' },
      ],
    },
  },
  {
    id: 'customer-segments',
    title: 'Customer Behavior (Unsupervised Clustering)',
    subtitle: '30 unlabeled shoppers with Age, Annual_Income_k, Spending_Score, Visits_Per_Month — shows Clustering without labels',
    recommendedTarget: null,
    data: {
      fileName: 'customer_segments_sample.csv',
      headers: ['Age', 'Annual_Income_k', 'Spending_Score', 'Visits_Per_Month'],
      rows: [
        { Age: 22, Annual_Income_k: 24, Spending_Score: 78, Visits_Per_Month: 9 },
        { Age: 24, Annual_Income_k: 28, Spending_Score: 82, Visits_Per_Month: 10 },
        { Age: 21, Annual_Income_k: 22, Spending_Score: 74, Visits_Per_Month: 8 },
        { Age: 25, Annual_Income_k: 31, Spending_Score: 85, Visits_Per_Month: 11 },
        { Age: 23, Annual_Income_k: 26, Spending_Score: 76, Visits_Per_Month: 9 },
        { Age: 44, Annual_Income_k: 62, Spending_Score: 48, Visits_Per_Month: 4 },
        { Age: 47, Annual_Income_k: 58, Spending_Score: 45, Visits_Per_Month: 5 },
        { Age: 41, Annual_Income_k: 65, Spending_Score: 52, Visits_Per_Month: 4 },
        { Age: 50, Annual_Income_k: 60, Spending_Score: 44, Visits_Per_Month: 3 },
        { Age: 45, Annual_Income_k: 64, Spending_Score: 50, Visits_Per_Month: 4 },
        { Age: 32, Annual_Income_k: 95, Spending_Score: 88, Visits_Per_Month: 12 },
        { Age: 35, Annual_Income_k: 102, Spending_Score: 91, Visits_Per_Month: 13 },
        { Age: 30, Annual_Income_k: 90, Spending_Score: 84, Visits_Per_Month: 11 },
        { Age: 34, Annual_Income_k: 98, Spending_Score: 89, Visits_Per_Month: 12 },
        { Age: 31, Annual_Income_k: 92, Spending_Score: 86, Visits_Per_Month: 11 },
        { Age: 38, Annual_Income_k: 96, Spending_Score: 18, Visits_Per_Month: 2 },
        { Age: 42, Annual_Income_k: 105, Spending_Score: 15, Visits_Per_Month: 1 },
        { Age: 36, Annual_Income_k: 88, Spending_Score: 22, Visits_Per_Month: 2 },
        { Age: 40, Annual_Income_k: 100, Spending_Score: 16, Visits_Per_Month: 2 },
        { Age: 39, Annual_Income_k: 93, Spending_Score: 20, Visits_Per_Month: 2 },
        { Age: 26, Annual_Income_k: 29, Spending_Score: 80, Visits_Per_Month: 9 },
        { Age: 48, Annual_Income_k: 61, Spending_Score: 47, Visits_Per_Month: 4 },
        { Age: 33, Annual_Income_k: 99, Spending_Score: 90, Visits_Per_Month: 12 },
        { Age: 37, Annual_Income_k: 91, Spending_Score: 19, Visits_Per_Month: 2 },
        { Age: 23, Annual_Income_k: 25, Spending_Score: 77, Visits_Per_Month: 8 },
        { Age: 46, Annual_Income_k: 63, Spending_Score: 49, Visits_Per_Month: 4 },
        { Age: 31, Annual_Income_k: 94, Spending_Score: 87, Visits_Per_Month: 12 },
        { Age: 41, Annual_Income_k: 101, Spending_Score: 17, Visits_Per_Month: 2 },
        { Age: 22, Annual_Income_k: 27, Spending_Score: 81, Visits_Per_Month: 10 },
        { Age: 43, Annual_Income_k: 59, Spending_Score: 46, Visits_Per_Month: 4 },
      ],
    },
  },
];
