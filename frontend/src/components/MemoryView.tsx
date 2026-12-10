import { useEffect, useState } from "react";
import { deleteMemoryFact, forgetMemory, getMemory } from "../api";
import type { MemoryResponse } from "../types";
import ConfirmDialog from "./ConfirmDialog";
import { SparkleIcon, TrashIcon } from "./icons";

const CATEGORY_LABELS: Record<string, string> = {
  research_interest: "Interest",
  field: "Field",
  expertise_level: "Expertise",
  current_project: "Project",
  answer_preference: "Answer style",
  tool_preference: "Tools",
};

const formatDate = (iso: string) => new Date(iso).toLocaleDateString();

export default function MemoryView() {
  const [memory, setMemory] = useState<MemoryResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [confirming, setConfirming] = useState(false);
  const [forgetting, setForgetting] = useState(false);
  const [forgetError, setForgetError] = useState<string | null>(null);

  useEffect(() => {
    getMemory()
      .then(setMemory)
      .catch((e: Error) => setError(e.message));
  }, []);

  const removeFact = async (factId: string) => {
    try {
      await deleteMemoryFact(factId);
      setMemory((m) => m && { ...m, facts: m.facts.filter((f) => f.id !== factId) });
    } catch (e) {
      setError((e as Error).message);
    }
  };

  const forgetEverything = async () => {
    setForgetting(true);
    setForgetError(null);
    try {
      await forgetMemory();
      setMemory({ facts: [], episodes: [] });
      setConfirming(false);
    } catch (e) {
      setForgetError((e as Error).message);
    } finally {
      setForgetting(false);
    }
  };

  const isEmpty = memory !== null && memory.facts.length === 0 && memory.episodes.length === 0;

  return (
    <div data-testid="memory-view" className="flex h-full flex-1 flex-col">
      <header
        className="flex items-center justify-between border-b px-6 py-3.5"
        style={{ borderColor: "var(--border)" }}
      >
        <h1 className="text-[15px] font-semibold text-[var(--text)]">Memory</h1>
        <button
          data-testid="memory-forget-all"
          onClick={() => setConfirming(true)}
          disabled={!memory || isEmpty}
          className="cursor-pointer rounded-lg border border-[var(--border)] px-3 py-1.5 text-sm text-[var(--danger)] transition-colors hover:bg-[var(--bg-sunken)] disabled:cursor-default disabled:opacity-40"
        >
          Forget everything
        </button>
      </header>

      <div className="flex-1 overflow-y-auto px-6 py-6">
        {error && (
          <p
            role="alert"
            className="mx-auto mb-4 max-w-3xl rounded-lg border border-[var(--danger)] px-3 py-2 text-sm text-[var(--danger)]"
          >
            {error}
          </p>
        )}

        {memory === null && !error && (
          <p className="text-center text-sm text-[var(--text-faint)]">Loading…</p>
        )}

        {isEmpty && (
          <div className="flex flex-col items-center gap-3 py-24 text-center">
            <SparkleIcon className="h-8 w-8 text-[var(--text-faint)]" />
            <h2 className="text-lg font-medium text-[var(--text)]">Nothing remembered yet</h2>
            <p className="max-w-md text-sm text-[var(--text-muted)]">
              As you chat, ResearchGPT picks up your research interests and answer preferences from
              what you write, and summarises past sessions. They will show up here.
            </p>
          </div>
        )}

        {memory && !isEmpty && (
          <div className="mx-auto flex max-w-3xl flex-col gap-8">
            <section>
              <h2 className="pb-2 text-[11px] font-medium tracking-wide text-[var(--text-faint)] uppercase">
                What I know about you
              </h2>
              {memory.facts.length === 0 ? (
                <p className="text-sm text-[var(--text-muted)]">No facts yet.</p>
              ) : (
                <ul className="flex flex-col gap-2">
                  {memory.facts.map((fact) => (
                    <li
                      key={fact.id}
                      data-testid="memory-fact"
                      className="flex items-start gap-3 rounded-xl border px-4 py-3"
                      style={{ borderColor: "var(--border)", background: "var(--bg-elevated)" }}
                    >
                      <span className="mt-0.5 shrink-0 rounded-md bg-[var(--bg-sunken)] px-2 py-0.5 text-[11px] font-medium text-[var(--text-muted)]">
                        {CATEGORY_LABELS[fact.category] ?? fact.category}
                      </span>
                      <div className="min-w-0 flex-1">
                        <p className="text-sm text-[var(--text)]">{fact.fact}</p>
                        <p className="mt-0.5 text-xs text-[var(--text-faint)]">
                          {formatDate(fact.updated_at)}
                        </p>
                      </div>
                      <button
                        data-testid="memory-fact-delete"
                        onClick={() => removeFact(fact.id)}
                        aria-label={`Forget “${fact.fact}”`}
                        title="Forget this"
                        className="flex h-8 w-8 shrink-0 cursor-pointer items-center justify-center rounded-lg text-[var(--text-faint)] transition-colors hover:bg-[var(--bg-sunken)] hover:text-[var(--danger)]"
                      >
                        <TrashIcon className="h-4 w-4" />
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </section>

            <section>
              <h2 className="pb-2 text-[11px] font-medium tracking-wide text-[var(--text-faint)] uppercase">
                Past sessions
              </h2>
              {memory.episodes.length === 0 ? (
                <p className="text-sm text-[var(--text-muted)]">No session summaries yet.</p>
              ) : (
                <ul className="flex flex-col gap-2">
                  {memory.episodes.map((episode) => (
                    <li
                      key={episode.id}
                      data-testid="memory-episode"
                      className="rounded-xl border px-4 py-3"
                      style={{ borderColor: "var(--border)", background: "var(--bg-elevated)" }}
                    >
                      <p className="text-xs text-[var(--text-faint)]">{formatDate(episode.updated_at)}</p>
                      <p className="mt-1 text-sm leading-relaxed text-[var(--text)]">{episode.summary}</p>
                    </li>
                  ))}
                </ul>
              )}
            </section>
          </div>
        )}
      </div>

      {confirming && (
        <ConfirmDialog
          title="Forget everything?"
          body="This permanently deletes every fact ResearchGPT has learned about you and all past-session summaries. Your threads and papers are not affected. This cannot be undone."
          confirmLabel="Forget everything"
          busy={forgetting}
          error={forgetError}
          onConfirm={forgetEverything}
          onCancel={() => {
            if (forgetting) return;
            setConfirming(false);
            setForgetError(null);
          }}
        />
      )}
    </div>
  );
}
