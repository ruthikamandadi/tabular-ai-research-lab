import React, { createContext, useContext, useState, useEffect, useCallback, useRef } from "react";
import { getStoredToken, setStoredToken, clearStoredToken, authApi } from "../services/api";

const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  const [user, setUser] = useState(undefined);
  const [authLoading, setAuthLoading] = useState(true);
  const isLoggingInRef = useRef(false);

  const checkSession = useCallback(async () => {
    const token = getStoredToken();
    if (!token) {
      setUser(null);
      setAuthLoading(false);
      return;
    }
    try {
      const res = await authApi.get("/auth/me");
      setUser(res.data.user);
    } catch (err) {
      if (err.response?.status === 401) {
        clearStoredToken();
        setUser(null);
      } else {
        // Network error, timeout, 502, 503, 504: NEVER log out or redirect
        setUser((prev) => prev || { email: "user@research.lab", _pendingSessionCheck: true });
      }
    } finally {
      setAuthLoading(false);
    }
  }, []);

  useEffect(() => {
    checkSession();
  }, [checkSession]);

  useEffect(() => {
    if (!user?._pendingSessionCheck) return undefined;
    let cancelled = false;
    let attempts = 0;
    const timer = window.setInterval(async () => {
      if (cancelled || attempts >= 20) {
        window.clearInterval(timer);
        return;
      }
      attempts += 1;
      try {
        const res = await authApi.get("/auth/me");
        if (!cancelled && res.data?.user) {
          setUser(res.data.user);
          window.clearInterval(timer);
        }
      } catch (err) {
        if (err.response?.status === 401 && !cancelled) {
          clearStoredToken();
          setUser(null);
          window.clearInterval(timer);
        }
      }
    }, 4000);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [user]);

  useEffect(() => {
    const handleUnauthorized = () => {
      // Do not log out on a 401 from any other request while the login is still in progress
      if (isLoggingInRef.current) {
        return;
      }
      clearStoredToken();
      setUser(null);
    };
    window.addEventListener("auth:unauthorized", handleUnauthorized);
    return () => window.removeEventListener("auth:unauthorized", handleUnauthorized);
  }, []);

  const login = useCallback(async (email, password) => {
    isLoggingInRef.current = true;
    try {
      const res = await authApi.post("/auth/login", { email, password });
      if (res.data?.token) {
        setStoredToken(res.data.token);
      }
      setUser(res.data.user);
      return res.data.user;
    } finally {
      isLoggingInRef.current = false;
    }
  }, []);

  const register = useCallback(async (name, email, password, confirm_password) => {
    isLoggingInRef.current = true;
    try {
      const res = await authApi.post("/auth/register", { name, email, password, confirm_password });
      if (res.data?.token) {
        setStoredToken(res.data.token);
      }
      setUser(res.data.user);
      return res.data.user;
    } finally {
      isLoggingInRef.current = false;
    }
  }, []);

  const logout = useCallback(async () => {
    try {
      await authApi.post("/auth/logout");
    } catch {
      // ignore
    } finally {
      clearStoredToken();
      setUser(null);
    }
  }, []);

  const value = { user, authLoading, login, register, logout, checkSession };
  return React.createElement(AuthContext.Provider, { value }, children);
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}
