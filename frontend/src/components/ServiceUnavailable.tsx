import AuthCard, { submitClass } from "./AuthCard";
import { useAuth } from "../context/AuthContext";

/** The server could not answer, so we do not know who this is or what they
 * have. Nothing is dropped; trying again starts from the sign-in check. */
export default function ServiceUnavailable() {
  const { logout } = useAuth();
  return (
    <AuthCard
      testId="service-unavailable"
      title="ResearchGPT is unavailable right now"
      subtitle="We couldn't reach your account. This is usually temporary, and nothing on this device was changed."
      footer={
        <button
          data-testid="service-logout"
          onClick={logout}
          className="font-medium text-[var(--accent)] hover:underline"
        >
          Log out
        </button>
      }
    >
      <button data-testid="service-retry" onClick={() => window.location.reload()} className={submitClass}>
        Try again
      </button>
    </AuthCard>
  );
}
