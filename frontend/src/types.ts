export interface Source { source_id: string; doc_name: string; page: number; page_end: number; section: string; text: string; score: number }
export interface Citation { source_id: string; doc_name: string; page: number; page_end: number }
export interface Grounded {
  answer: string; citations: Citation[]; sources: Record<string, Source>; invalid_citations: string[];
  citation_coverage: number; refused: boolean; retrieval_mode?: string;
  refusal_reason?: "no_match" | "model_declined" | null; unverified_numbers?: { number: string; sentence: string; source_ids: string[] }[];
}
export interface DocInfo { doc_name: string; status: string; pages?: number; chunks?: number; ocr_pages?: number; tables?: number; error?: string | null }
export interface Evidence { source_id: string; doc_name: string; page: number; text: string; quote_verified: boolean }
export interface VerifyResult {
  claim: string; verdict: "supported" | "partially_supported" | "unsupported"; confidence: number; reasoning: string;
  supporting_evidence: Evidence[]; contradicting_evidence: Evidence[]; caveats: string[]; verdict_adjusted: boolean;
}
export interface ExtractResult { extraction_type: string; records: Record<string, any>[]; chunks_scanned: number; docs_scanned: number; unverified_quotes: number;
  scope: "top" | "full"; complete: boolean; batches: number; failed_batches: number; truncated_batches: number }
export interface EvalReport { summary: Record<string, any>; results: Record<string, any>[]; config: Record<string, any> }
