-- Runs once, when the dev container's volume is first created: a separate
-- database for the opt-in Postgres tests (pytest -m postgres).
CREATE DATABASE papeer_test OWNER papeer;
