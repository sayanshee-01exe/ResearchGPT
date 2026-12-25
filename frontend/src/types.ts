export interface Session {
  id: string;
  name: string;
  created_at: string;
  is_named: boolean;
  user_id?: string;
}

export interface User {
  id: string;
  email: string;
  name: string;
  created_at: string;
}

export interface AuthResponse {
  token: string;
  user: User;
}

export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  turn?: number;
  graph_state?: Record<string, unknown>;
  pending?: boolean;
  isBtw?: boolean;
  /** Which question sent from this page it belongs to; none when loaded from the server. */
  requestId?: number;
  /** Human-readable name of the graph step currently running. */
  stage?: string;
}

export interface MemoryFact {
  id: string;
  fact: string;
  category: string;
  source_session_id: string | null;
  created_at: string;
  updated_at: string;
}

export interface MemoryEpisode {
  id: string;
  session_id: string;
  summary: string;
  topics: string[];
  papers: string[];
  turn_count: number;
  started_at: string;
  updated_at: string;
}

export interface MemoryResponse {
  facts: MemoryFact[];
  episodes: MemoryEpisode[];
}

export interface DocResult {
  name: string;
  status: "ok" | "error";
  error?: string;
  /** e.g. "contains text that looks like instructions to an AI"; the document was still added. */
  warnings?: string[];
}

export type ChatStreamEvent =
  | { type: "token"; content: string }
  | { type: "stage"; node: string; label: string }
  | { type: "blocked"; message: string }
  | { type: "error"; message: string }
  | {
      type: "done";
      answer?: string;
      graph_state?: Record<string, unknown>;
      session_name?: string | null;
    };
