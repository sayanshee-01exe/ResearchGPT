import { Navigate, useLocation } from "react-router-dom";
import type { ReactNode } from "react";
import ServiceUnavailable from "./ServiceUnavailable";
import { useAuth } from "../context/AuthContext";

export default function ProtectedRoute({ children }: { children: ReactNode }) {
  const { user, loading, unavailable } = useAuth();
  const location = useLocation();

  // Wait for the stored token to be validated, otherwise a logged-in user
  // reloading the page would be bounced to /login for a moment.
  if (loading) {
    return (
      <div
        data-testid="auth-loading"
        className="flex h-screen items-center justify-center bg-[var(--bg)] text-[var(--text-faint)]"
      >
        Loading ResearchGPT…
      </div>
    );
  }

  if (!user && unavailable) return <ServiceUnavailable />;

  if (!user) {
    return <Navigate to="/login" replace state={{ from: location.pathname }} />;
  }

  return <>{children}</>;
}
