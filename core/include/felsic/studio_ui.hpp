// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.
// Auto-synced from desktop/ui/* via tools/sync-ui.{ps1,sh} (UTF-8 no BOM, chunked <= 12 KiB for MSVC C2026).

#pragma once

#include <string>

namespace felsic::ui {
inline const std::string kStudioHtml =
    std::string(R"FELSIC_UI_RAW(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<meta name="theme-color" content="#0c0e11" />
<meta name="apple-mobile-web-app-capable" content="yes" />
<link rel="manifest" href="manifest.json" />
<title>Felsic Studio</title>
<style>
/* Copyright (c) 2026 cobra91.
 * SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
 * See LICENSE and NOTICE in the repository root.
 */

:root {
    color-scheme: dark;
    --sidebar: #0c0e11;
    --canvas: #12151a;
    --surface: #181c23;
    --surface-hover: #1f242d;
    --border: #252b34;
    --border-strong: #323a46;
    --text: #eceff4;
    --muted: #8a93a2;
    --subtle: #5f6876;
    --cyan: #38bdf8;
    --amber: #f59e0b;
    --green: #34d399;
    --red: #f87171;
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
    background: var(--sidebar);
    color: var(--text);
    display: flex;
    overflow: hidden;
    -webkit-font-smoothing: antialiased;
  }
  /* Expert-only visibility */
  body:not(.expert) .expert-only { display: none !important; }

  aside.sidebar {
    width: 260px;
    min-width: 260px;
    background: var(--sidebar);
    border-right: 1px solid #1a1e25;
    display: flex;
    flex-direction: column;
    padding: 14px 12px;
    transition: margin-left .2s ease;
  }
  aside.sidebar.collapsed { margin-left: -260px; }
  .sb-top {
    display: flex; align-items: center; justify-content: space-between;
    padding: 4px 6px 14px;
  }
  .brand { display: flex; align-items: center; gap: 10px; text-decoration: none; color: inherit; cursor: pointer; }
  .brand img { width: 24px; height: 24px; border-radius: 6px; }
  .brand strong { font-size: 15.5px; font-weight: 600; letter-spacing: -0.2px; }
  .icon-btn {
    width: 34px; height: 34px; border-radius: 9px; border: 1px solid transparent;
    background: transparent; color: var(--muted); cursor: pointer;
    display: inline-flex; align-items: center; justify-content: center; font-size: 14px;
    transition: background .15s, color .15s, border-color .15s;
  }
  .icon-btn:hover { background: var(--surface); color: var(--text); border-color: var(--border); }

  .new-btn {
    width: 100%; display: flex; align-items: center; gap: 9px;
    padding: 10px 14px; border-radius: 11px;
    border: 1px solid var(--border); background: var(--surface);
    color: var(--text); font-size: 13px; font-weight: 500; cursor: pointer;
    margin-bottom: 16px; transition: background .15s, border-color .15s;
  }
  .new-btn:hover { background: var(--surface-hover); border-color: var(--border-strong); }

  .sb-label {
    font-size: 11px; font-weight: 600; color: var(--subtle);
    padding: 4px 10px; letter-spacing: 0.2px;
  }
  .sb-history {
    flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 2px;
  }
  .hist-row {
    display: flex; align-items: center; gap: 2px; border-radius: 7px; padding-right: 2px;
  }
  .hist-row:hover, .hist-row.active { background: var(--surface); }
  .hist-row .hist-item { flex: 1; min-width: 0; background: transparent !important; }
  .hist-del {
    width: 22px; height: 22px; border: none; border-radius: 5px; background: transparent;
    color: var(--subtle); font-size: 14px; line-height: 1; cursor: pointer;
    opacity: 0; display: inline-flex; align-items: center; justify-content: center; flex-shrink: 0;
  }
  .hist-row:hover .hist-del, .hist-row:focus-within .hist-del { opacity: 1; }
  .hist-del:hover { color: var(--red); background: rgba(248,113,113,0.12); }
  .hist-del:focus-visible { opacity: 1; outline: 1px solid var(--cyan); }
  .hist-item {
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
    padding: 8px 10px; border-radius: 8px; border: none; width: 100%; text-align: left;
    background: transparent; color: var(--muted); font-size: 13px; cursor: pointer;
  }
  .hist-item span.t { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .hist-item small { color: var(--subtle); font-size: 11px; flex-shrink: 0; }
  .hist-item:hover { background: var(--surface); color: var(--text); }
  .hist-item.active { background: var(--surface); color: var(--text); font-weight: 500; }

  .sb-bottom {
    border-top: 1px solid #1a1e25; padding-top: 10px;
    display: flex; flex-direction: column; gap: 3px;
  }
  .status-card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
    padding: 9px 10px; margin-bottom: 6px; cursor: pointer; text-align: left; width: 100%;
    color: var(--text);
  }
  .status-card:hover { border-color: var(--border-strong); }
  .status-card .sc-title { font-size: 12px; font-weight: 600; display: flex; align-items: center; justify-content: space-between; }
  .status-card .sc-sub { font-size: 11px; color: var(--muted); margin-top: 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--green); display: inline-block; }
  .dot.off { background: var(--amber); }

  .nav-item {
    display: flex; align-items: center; gap: 10px;
    padding: 8px 10px; border-radius: 8px; border: none; background: transparent;
    color: var(--muted); font-size: 13px; cursor: pointer; width: 100%; text-align: left;
  }
  .nav-item:hover { background: var(--surface); color: var(--text); }
  .nav-item.active { background: var(--surface); color: var(--text); }

  /* Expert Mode Switch */
  .expert-row {
    display: flex; align-items: center; justify-content: space-between; width: 100%;
    padding: 8px 10px; margin-top: 4px; border-radius: 8px; border: none; background: transparent;
    font-size: 12px; color: var(--muted); cursor: pointer; user-select: none; text-align: left;
  }
  .expert-row:hover { background: var(--surface); color: var(--text); }
  .switch {
    position: relative; width: 32px; height: 18px; background: #262c36;
    border-radius: 99px; transition: background .2s ease; flex-shrink: 0;
  }
  .switch::after {
    content: ""; position: absolute; top: 2px; left: 2px; width: 14px; height: 14px;
    border-radius: 50%; background: var(--muted); transition: transform .2s ease, background .2s ease;
  }
  body.expert .switch { background: #1d4e66; }
  body.expert .switch::after { transform: translateX(14px); background: var(--cyan); }

  /* Main Area */
  .main-wrap {
    flex: 1; display: flex; flex-direction: column; padding: 10px 10px 10px 0; min-width: 0;
  }
  .shell {
    flex: 1; display: flex; flex-direction: column;
    background: var(--canvas); border: 1px solid rgba(255, 255, 255, 0.06); border-radius: 16px;
    overflow: hidden; min-height: 0;
  }
  header.topbar {
    height: 54px; min-height: 54px; display: flex; align-items: center;
    justify-content: space-between; padding: 0 20px; border-bottom: 1px solid #1b2028;
    gap: 14px;
  }
  .tb-left, .tb-right { display: flex; align-items: center; gap: 10px; min-width: 0; }
  .tb-title { font-size: 13.5px; font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .lang-seg {
    display: inline-flex; align-items: center; gap: 2px; padding: 3px;
    border-radius: 10px; background: #141820; border: 1px solid var(--border); flex-shrink: 0;
  }
  .lang-seg-btn {
    height: 28px; min-width: 32px; padding: 0 9px; border-radius: 7px; border: none;
    background: transparent; color: var(--muted); font-size: 11.5px; font-weight: 600;
    letter-spacing: 0.25px; cursor: pointer; transition: background .14s, color .14s;
  }
  .lang-seg-btn:hover { color: var(--text); background: rgba(255, 255, 255, 0.04); }
  .lang-seg-btn.active { background: #232a37; color: var(--text); box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.07); }
  .lang-seg-btn:focus-visible { outline: 2px solid var(--cyan); outline-offset: 1px; }
  .sr-only {
    position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px;
    overflow: hidden; clip: rect(0, 0, 0, 0); white-space: nowrap; border: 0;
  }
  .pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 6px 12px; border-radius: 99px; font-size: 12px;
    border: 1px solid var(--border); background: var(--surface); color: var(--muted);
    cursor: pointer; flex-shrink: 0;
  }
  .pill:hover { color: var(--text); border-color: var(--border-strong); }
  .pill.cross { color: var(--cyan); border-color: #214a60; }
  .pill.split { color: var(--amber); border-color: #5b4319; }

  .view { flex: 1; overflow-y: auto; display: flex; flex-direction: column; min-height: 0; }
  @media (max-width: 900px) {
    .main-wrap { padding: 0; }
    .shell { border-radius: 0; border: none; }
    aside.sidebar {
      position: fixed;
      inset: 0 auto 0 0;
      z-index: 70;
      box-shadow: 0 0 48px rgba(0, 0, 0, 0.68);
    }
    aside.sidebar.collapsed { box-shadow: none; }
    header.topbar { padding: 0 14px; }
  }

  .auth-overlay {
    position: fixed;
    inset: 0;
    z-index: 100;
    background: rgba(12, 14, 17, 0.88);
    backdrop-filter: blur(6px);
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 20px;
  }
  .auth-card {
    width: 100%;
    max-width: 400px;
    background: var(--surface);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 18px;
    padding: 28px;
    display: flex;
    flex-direction: column;
    gap: 14px;
    box-shadow: 0 24px 56px rgba(0, 0, 0, 0.56);
  }
  .auth-card h3 { margin: 0; font-size: 16px; }
  .auth-card p { margin: 0; font-size: 13px; color: var(--muted); }
  .auth-card input {
    background: #0d1016;
    border: 1px solid var(--border);
    border-radius: 8px;
    color: var(--text);
    padding: 10px 12px;
    font-size: 14px;
  }
  .auth-card input:focus { outline: 1px solid var(--cyan); border-color: var(--cyan); }
  .auth-err { font-size: 12px; color: var(--red); }

  .hidden { display: none !important; }

  .center-stage {
    flex: 1; display: flex; flex-direction: column; align-items: center;
    justify-content: center; padding: 28px 20px 36px; gap: 10px; min-height: 0;
  }
  .center-stage.has-messages { justify-content: flex-end; padding: 0; min-height: 0; gap: 0; }
  .hero { display: flex; flex-direction: column; align-items: center; text-align: center; margin-bottom: 14px; }
  .hero img { width: 48px; height: 48px; border-radius: 11px; margin-bottom: 14px; }
  .hero h1 { margin: 0; font-size: 28px; font-weight: 600; letter-spacing: -0.5px; }
  .hero p { margin: 8px 0 0; font-size: 14px; color: var(--muted); }

  .stream {
    flex: 1; min-height: 0; width: 100%; max-width: 780px; margin: 0 auto;
    padding: 24px 20px 12px; overflow-y: auto; display: flex; flex-direction: column; gap: 18px;
    scrollbar-width: thin; scrollbar-color: #2f3744 transparent;
  }
  .stream::-webkit-scrollbar, .cv-popover::-webkit-scrollbar, .cv-pop-body::-webkit-scrollbar, .cv-quick-body::-webkit-scrollbar { width: 6px; }
  .stream::-webkit-scrollbar-track, .cv-popover::-webkit-scrollbar-track, .cv-pop-body::-webkit-scrollbar-track, .cv-quick-body::-webkit-scrollbar-track { background: transparent; }
  .stream::-webkit-scrollbar-thumb, .cv-popover::-webkit-scrollbar-thumb, .cv-pop-body::-webkit-scrollbar-thumb, .cv-quick-body::-webkit-scrollbar-thumb { background: #2f3744; border-radius: 99px; }
  .stream::-webkit-scrollbar-button, .cv-pop-body::-webkit-scrollbar-button, .cv-quick-body::-webkit-scrollbar-button { display: none; height: 0; width: 0; }
  .turn { display: flex; flex-direction: column; gap: 8px; }
  .bubble-user {
    align-self: flex-end; max-width: 82%; padding: 10px 14px; border-radius: 14px;
    background: #1d2633; border: 1px solid #293546; font-size: 14px; line-height: 1.5; white-space: pre-wrap;
  }
  .bubble-bot {
    align-self: flex-start; max-width: 88%; font-size: 14px; line-height: 1.6;
    color: var(--text); white-space)FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW(: pre-wrap;
  }
  .bubble-err {
    align-self: flex-start; max-width: 88%; padding: 10px 13px; border-radius: 10px;
    background: #2b181b; border: 1px solid #59262c; color: #fca5a5; font-size: 13px;
  }
  .media-card {
    align-self: flex-start; background: var(--surface); border: 1px solid var(--border);
    border-radius: 12px; padding: 10px; max-width: 520px; width: 100%;
  }
  .media-card img { width: 100%; display: block; border-radius: 8px; background: #0b0d10; }
  .media-meta {
    display: flex; justify-content: space-between; align-items: center;
    margin-top: 8px; font-size: 12px; color: var(--muted); gap: 8px;
  }
  .media-loading {
    min-height: 160px; display: flex; flex-direction: column; align-items: center; justify-content: center;
    gap: 10px; padding: 18px 24px; background: #0f1217; border-radius: 8px; color: var(--muted); font-size: 13px;
  }
  .media-progress-row {
    width: 100%; max-width: 320px; display: flex; justify-content: space-between; align-items: center;
    font-size: 12px; color: var(--text); gap: 10px;
  }
  .media-progress-pct { color: var(--muted); font-variant-numeric: tabular-nums; font-size: 11px; flex-shrink: 0; }
  .media-progress-track {
    width: 100%; max-width: 320px; height: 6px; border-radius: 999px;
    background: #1f242d; overflow: hidden;
  }
  .media-progress-fill {
    height: 100%; width: 6%; border-radius: 999px;
    background: linear-gradient(90deg, var(--amber), var(--cyan));
    transition: width 0.35s ease;
  }

  .composer-outer { width: 100%; max-width: 740px; margin: 0 auto; padding: 0 20px; position: relative; overflow: visible; flex-shrink: 0; }
  .center-stage.has-messages .composer-outer { max-width: 820px; padding: 10px 24px 18px; }
  .composer-anchor { position: relative; overflow: visible; }
  .composer {
    background: var(--surface); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 18px;
    overflow: hidden; box-shadow: 0 16px 42px rgba(0, 0, 0, 0.34);
    transition: border-color .18s ease, box-shadow .18s ease;
  }
  .composer:focus-within {
    border-color: rgba(56, 189, 248, 0.32);
    box-shadow: 0 18px 46px rgba(0, 0, 0, 0.42), 0 0 0 1px rgba(56, 189, 248, 0.14);
  }
  .composer-top {
    display: flex; align-items: center; justify-content: space-between;
    padding: 13px 18px; border-bottom: 1px solid #202630; gap: 12px;
  }
  .model-info { display: flex; align-items: center; gap: 12px; min-width: 0; flex: 1; }
  .model-meta { min-width: 0; }
  .model-badge {
    width: 34px; height: 34px; border-radius: 10px;
    background: #10141a; border: 1px solid var(--border);
    display: inline-flex; align-items: center; justify-content: center; font-size: 14px; flex-shrink: 0;
  }
  .model-title { font-size: 13.5px; font-weight: 600; }
  .seg-switch {
    display: inline-flex;
    align-items: center;
    gap: 2px;
    padding: 3px;
    border-radius: 10px;
    background: #0d1016;
    border: 1px solid var(--border);
    margin-bottom: 3px;
  }
  .seg-btn {
    border: none;
    background: transparent;
    color: var(--muted);
    font-size: 12px;
    font-weight: 600;
    padding: 5px 11px;
    border-radius: 7px;
    cursor: pointer;
    transition: background-color 0.12s ease, color 0.12s ease;
  }
  .seg-btn:hover { color: var(--text); }
  .seg-btn.active {
    background: #2b2214;
    color: var(--amber);
    box-shadow: inset 0 0 0 1px #5b4319;
  }
  .seg-btn:focus-visible { outline: 1px solid var(--cyan); outline-offset: 1px; }
  .model-sub { font-size: 11.5px; color: var(--muted); }
  .top-actions { display: flex; align-items: center; gap: 8px; }
  .gear-btn {
    width: 34px; height: 34px; border-radius: 9px; border: 1px solid transparent;
    background: transparent; color: var(--muted); cursor: pointer; font-size: 15px;
    display: inline-flex; align-items: center; justify-content: center;
  }
  .gear-btn:hover, .gear-btn.open { background: var(--surface-hover); color: var(--text); border-color: var(--border); }
  .status-chip {
    padding: 6px 12px; border-radius: 9px; font-size: 12px; font-weight: 500;
    background: #232934; color: var(--text); border: 1px solid var(--border-strong);
    font-family: inherit; cursor: default;
  }
  .status-chip.ready { color: var(--green); border-color: #1f4d3b; background: #12261e; }
  .status-chip.off { color: var(--muted); }
  .status-chip.off.clickable {
    cursor: pointer; color: var(--amber); border-color: #5b4319; background: #261e12;
    transition: background .14s, border-color .14s;
  }
  .status-chip.off.clickable:hover { background: #332716; border-color: #7c5b22; }
  .status-chip.off.clickable:focus-visible { outline: 2px solid var(--cyan); outline-offset: 2px; }

  .setup-callout {
    display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
    padding: 10px 18px; background: #161b24; border-bottom: 1px solid #202630;
    font-size: 12.5px; color: var(--muted);
  }
  .setup-callout-msg { flex: 1 1 220px; line-height: 1.45; }
  .setup-callout-btn { flex-shrink: 0; }

  .adv-drawer {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px;
    padding: 14px 18px; background: #13171d; border-bottom: 1px solid #202630;
  }
  @media (max-width: 640px) { .adv-drawer { grid-template-columns: 1fr 1fr; } }
  .adv-drawer label { display: block; font-size: 11.5px; color: var(--muted); margin-bottom: 5px; }
  .adv-drawer input {
    width: 100%; height: 36px; background: var(--canvas); color: var(--text);
    border: 1px solid var(--border); border-radius: 9px; padding: 0 10px; font-size: 12.5px;
  }

  .composer-body { display: flex; align-items: flex-start; min-width: 0; }
  .composer-input-col { flex: 1; min-width: 0; display: flex; flex-direction: column; }
  .composer textarea {
    width: 100%; border: none; outline: none; resize: none;
    background: transparent; color: var(--text); font-family: inherit;
    font-size: 14.5px; line-height: 1.55; padding: 16px 18px 10px; min-height: 64px; max-height: 200px;
  }
  .composer textarea::placeholder { color: var(--subtle); }
  .composer-bot {
    display: flex; align-items: flex-end; justify-content: space-between;
    padding: 10px 14px 14px; gap: 10px; flex-wrap: wrap;
  }
  .mode-pills { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; min-width: 0; flex: 1 1 240px; }
  .composer-actions { display: inline-flex; align-items: center; gap: 8px; flex-shrink: 0; margin-left: auto; }
  .chip {
    padding: 0 13px; border-radius: 10px; border: 1px solid var(--border);
    background: transparent; color: var(--muted); font-size: 12.5px; font-weight: 500; cursor: pointer;
    display: inline-flex; align-items: center; justify-content: center; gap: 6px; height: 36px;
    transition: background .14s, border-color .14s, color .14s;
  }
  .chip.icon-chip { width: 36px; padding: 0; }
  .chip:hover { color: var(--text); background-color: var(--surface-hover); border-color: var(--border-strong); }
  .chip.img-active { background: #2b2214; color: var(--amber); border-color: #5b4319; }
  .chip.chat-active { background: #142633; color: var(--cyan); border-color: #214a60; }
  select.chip {
    display: inline-block;
    appearance: none;
    -webkit-appearance: none;
    -moz-appearance: none;
    height: 36px;
    line-height: 34px;
    padding: 0 32px 0 12px;
    max-width: min(240px, 100%);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    vertical-align: middle;
    color: var(--text);
    background-color: #151a22;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 12 12'%3E%3Cpath d='M2.5 4.25L6 7.75l3.5-3.5' stroke='%239aa4b2' stroke-width='1.6' stroke-linecap='round' stroke-linejoin='round' fill='none'/%3E%3C/svg%3E");
    background-repeat: no-repeat;
    background-position: right 10px center;
  }
  select::picker-icon { display: none !important; }
  select::-ms-expand { display: none; }
  select.chip option { background: #14181f; color: var(--text); }
  .send-btn {
    flex-shrink: 0;
    width: 36px; height: 36px; border-radius: 10px; border: none;
    background: var(--text); color: #0c0e11;
    cursor: pointer; display: inline-flex; align-items: center; justify-content: center;
    transition: opacity .14s, transform .12s;
  }
  .send-btn:hover { opacity: 0.92; transform: translateY(-1px); }
  .send-btn:active { transform: translateY(0); }
  .send-btn:disabled { opacity: 0.35; cursor: not-allowed; transform: none; }

  .hint-line {
    text-align: center; margin-top: 12px; font-size: 12px; color: var(--subtle);
  }
  .offline-banner {
    margin: 14px auto 0; max-width: 740px; width: calc(100% - 32px);
    padding: 12px 16px; border-radius: 12px; font-size: 13px;
    background: #2b181b; border: 1px solid #59262c; color: #fca5a5; text-align: center;
  }

  .page { max-width: 900px; width: 100%; margin: 0 auto; padding: 32px 28px 40px; }
  .page h2 { margin: 0 0 8px; font-size: 21px; font-weight: 600; letter-spacing: -0.3px; }
  .page p.desc { margin: 0 0 22px; font-size: 13.5px; color: var(--muted); line-height: 1.5; }
  .models-tabs {
    display: inline-flex; align-items: center; gap: 4px; padding: 4px;
    border-radius: 12px; background: #141820; border: 1px solid var(--border);
    margin: 0 0 20px; max-width: 100%; overflow-x: auto;
  }
  .models-tab {
    border: none; background: transparent; color: var(--muted);
    font-size: 13px; font-weight: 600; padding: 7px 14px; border-radius: 8px;
    cursor: pointer; white-space: nowrap; transition: background .14s, color .14s;
  }
  .models-tab:hover { color: var(--text); background: rgba(255,255,255,0.04); }
  .models-tab.active {
    background: #232a37; color: var(--text);
    box-shadow: inset 0 0 0 1px rgba(255,255,255,0.08);
  }
  .catalog-toolbar {
    display: flex; flex-direction: column; gap: 10px; margin-bottom: 16px;
  }
  .catalog-search { width: 100%; max-width: 340px; height: 36px; }
  .catalog-filters { display: flex; flex-wrap: wrap; gap: 6px; }
  .catalog-filters .chip { height: 30px; padding: 0 11px; font-size: 12px; }
  .catalog-filters .chip.active {
    background: #142633; color: var(--cyan); border-color: #214a60;
  }
  .badge.split { color: var(--amber); border-color: #5b4319; background: #261e12; }
  .badge.hybrid { color: var(--cyan); border-color: #214a60; background: #12212b; }
  .card-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  .card {
    background: var(--surface); border: 1px solid rgba(255, 255, 255, 0.07); border-radius: 16px; padding: 20px 22px;
  }
  @media (max-width: 900px) {
    .page { padding: 22px 16px 32px; }
    .card-grid { grid-template-columns: 1fr; }
  }
  @media (max-width: 768px) {
    .center-stage { padding: 16px 14px 20px; }
    .hero h1 { font-size: 24px; }
    .stream { padding: 18px 14px 12px; gap: 16px; }
    .composer-outer { padding: 0 12px; }
    .center-stage.has-messages .composer-outer { padding: 8px 12px 14px; }
    .composer { border-radius: 16px; }
    .composer-bot { flex-wrap: wrap; }
    .mode-pills { flex-wrap: wrap; }
    .media-card { max-width: 100%; }
  }
  .card h3 { margin: 0 0 4px; font-size: 14px; font-weight: 600; }
  .vram-bar { height: 6px; background: #262c36; border-radius: 99px; overflow: hidden; margin: 12px 0 8px; }
  .vram-bar > i { display: block; height: 100%; background: linear-gradient(90deg, var(--cyan), var(--amber)); }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 10px 8px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 500; font-size: 12px; }
  .badge {
    display: inline-block; padding: 2px 8px; border-radius: 99px; font-size: 11px; font-weight: 600;
    background: #252b34; color: var(--text);
  }
  .badge.completed { background: #122a20; color: var(--green); }
  .badge.running, .badge.queued { background: #132838; color: var(--cyan);)FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW( }
  .badge.failed, .badge.rejected { background: #361a1d; color: var(--red); }

  footer.attr {
    padding: 6px 16px; border-top: 1px solid #1b2028; font-size: 11px; color: var(--subtle);
    display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap;
  }
  .pill-btn {
    display: inline-flex; align-items: center; justify-content: center;
    padding: 6px 12px; border-radius: 99px; font-size: 12px; font-weight: 500;
    border: 1px solid var(--border-strong); background: var(--surface);
    color: var(--text); cursor: pointer; transition: background .15s, border-color .15s;
  }
  .pill-btn:hover { background: var(--surface-hover); border-color: var(--muted); }
  .pill-btn.active { background: var(--cyan); border-color: var(--cyan); color: #09131a; font-weight: 600; }
  .pill-btn:disabled { opacity: 0.55; cursor: wait; }

.attach-preview {
  display: flex; align-items: center; gap: 8px;
  padding: 6px 8px; margin: 10px 14px 0; border-radius: 8px;
  background: var(--surface-hover); border: 1px solid var(--border);
  font-size: 12px; color: var(--muted);
}
.attach-thumb {
  width: 36px; height: 36px; object-fit: cover; border-radius: 6px;
  border: 1px solid var(--border-strong); flex-shrink: 0;
}
.attach-name {
  flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.attach-remove {
  width: 22px; height: 22px; border-radius: 6px; border: none;
  background: transparent; color: var(--muted); cursor: pointer; font-size: 14px;
}
.attach-remove:hover { background: var(--surface); color: var(--text); }

  /* Rich Markdown, Syntax-Highlighted Code Cards & Math Formula Boxes */
  .bubble-bot.md-rich {
    white-space: normal;
    width: 100%;
    max-width: 100%;
    min-width: 0;
    overflow-wrap: break-word;
    line-height: 1.65;
  }
  .bubble-bot.md-rich > :first-child { margin-top: 0; }
  .bubble-bot.md-rich > :last-child { margin-bottom: 0; }
  .md-p { margin: 0 0 10px; }
  .md-h1, .md-h2, .md-h3, .md-h4 {
    margin: 14px 0 8px;
    font-weight: 600;
    color: #f4f7fb;
    letter-spacing: -0.2px;
    line-height: 1.3;
  }
  .md-h1 { font-size: 18px; border-bottom: 1px solid var(--border); padding-bottom: 4px; }
  .md-h2 { font-size: 16px; }
  .md-h3 { font-size: 14.5px; }
  .md-h4 { font-size: 13.5px; color: #d5dce6; }
  .md-ul, .md-ol { margin: 6px 0 10px; padding-left: 22px; }
  .md-ul li, .md-ol li { margin: 4px 0; }
  .md-ul li::marker, .md-ol li::marker { color: var(--muted); }
  .md-quote {
    margin: 10px 0;
    padding: 7px 12px;
    border-left: 3px solid var(--border-strong);
    background: rgba(255, 255, 255, 0.025);
    border-radius: 0 8px 8px 0;
    color: #c2cad6;
  }
  .md-hr { border: none; border-top: 1px solid var(--border); margin: 12px 0; }
  .md-code-inline {
    font-family: ui-monospace, SFMono-Regular, "JetBrains Mono", Menlo, Consolas, monospace;
    font-size: 0.87em;
    padding: 1px 5px;
    border-radius: 5px;
    background: #1a202b;
    border: 1px solid #283140;
    color: #dbeafe;
  }
  .md-link {
    color: var(--cyan);
    text-decoration: none;
    border-bottom: 1px solid rgba(56, 189, 248, 0.35);
  }
  .md-link:hover { border-bottom-color: var(--cyan); }
  .md-table-wrap {
    overflow-x: auto;
    margin: 10px 0;
    border: 1px solid var(--border);
    border-radius: 9px;
    background: #0e1218;
  }
  .md-table { width: 100%; border-collapse: collapse; font-size: 13px; }
  .md-table th, .md-table td {
    padding: 7px 11px;
    text-align: left;
    border-bottom: 1px solid #1e2430;
  }
  .md-table th { background: #141923; color: #f1f5f9; font-weight: 600; }
  .md-table tr:last-child td { border-bottom: none; }

  /* Dedicated Syntax-Highlighted Code Block Card */
  .code-card {
    margin: 10px 0;
    border-radius: 10px;
    border: 1px solid #262e3c;
    background: #0b0e14;
    overflow: hidden;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.22);
  }
  .code-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 6px 10px 6px 12px;
    background: #141923;
    border-bottom: 1px solid #212836;
  }
  .code-lang {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.45px;
    text-transform: uppercase;
    color: #9aa5b6;
  }
  .code-lang-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--cyan);
    flex-shrink: 0;
  }
  .code-lang-dot.lang-python { background: #60a5fa; }
  .code-lang-dot.lang-html { background: #f87171; }
  .code-lang-dot.lang-css { background: #38bdf8; }
  .code-lang-dot.lang-js { background: #fbbf24; }
  .code-lang-dot.lang-sh { background: #34d399; }
  .code-lang-dot.lang-cpp { background: #c084fc; }
  .code-lang-dot.lang-json { background: #a78bfa; }
  .code-copy {
    padding: 3px 9px;
    border-radius: 6px;
    border: 1px solid #2b3444;
    background: #1a202c;
    color: #cbd5e1;
    font-size: 11px;
    font-weight: 500;
    cursor: pointer;
    transition: background .15s ease, border-color .15s ease, color .15s ease;
  }
  .code-copy:hover { background: #222a3a; border-color: #3a465b; color: #f8fafc; }
  .code-copy.copied { background: #122820; border-color: #1f5440; color: #6ee7b7; }
  .code-pre {
    margin: 0;
    padding: 12px 14px;
    overflow-x: auto;
    font-family: ui-monospace, SFMono-Regular, "JetBrains Mono", Menlo, Consolas, monospace;
    font-size: 13px;
    line-height: 1.55;
    color: #e2e8f0;
    tab-size: 2;
    scrollbar-width: thin;
    scrollbar-color: #2f3744 transparent;
  }
  .code-pre::-webkit-scrollbar, .math-block::-webkit-scrollbar { height: 6px; }
  .code-pre::-webkit-scrollbar-track, .math-block::-webkit-scrollbar-track { background: transparent; }
  .code-pre::-webkit-scrollbar-thumb, .math-block::-webkit-scrollbar-thumb { background: #2f3744; border-radius: 99px; }
  .code-pre code { font-family: inherit; white-space: pre; }
  .tok-kw { color: #c084fc; font-weight: 500; }
  .tok-fn { color: #60a5fa; }
  .tok-str { color: #6ee7b7; }
  .tok-num { color: #fbbf24; }
  .tok-com { color: #6b7688; font-style: italic; }
  .tok-typ { color: #38bdf8; }
  .tok-tag { color: #f87171; }
  .tok-attr { color: #fbbf24; }
  .tok-prop { color: #7dd3fc; }
  .tok-op { color: #94a3b8; }

  /* Dedicated Mathematical Formula Box & Inline Math */
  .math-block {
    display: block;
    margin: 10px 0;
    padding: 14px 18px;
    border-radius: 10px;
    background: #0f131b;
    border: 1px solid #252e3e;
    border-left: 3px solid var(--cyan);
    overflow-x: auto;
    text-align: center;
    font-family: "Cambria Math", "STIX Two Math", "Latin Modern Math", "Liberation Serif", Georgia, "Times New Roman", serif;
    font-size: 18px;
    line-height: 1.55;
    color: #f3f6fb;
    scrollbar-width: thin;
    scrollbar-color: #2f3744 transparent;
  }
  .math-inline {
    display: inline;
    padding: 1px 4px;
    border-radius: 4px;
    background: rgba(56, 189, 248, 0.08);
    font-family: "Cambria Math", "STIX Two Math", "Latin Modern Math", "Liberation Serif", Georgia, "Times New Roman", serif;
    font-size: 1.08em;
    color: #f1f5f9;
  }
  .m-var { font-style: italic; }
  .m-rm {
    font-style: normal;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif;
    font-size: 0.86em;
  }
  .m-fn { font-style: normal; margin: 0 2px; }
  .m-bf { font-weight: 700; font-style: normal; }
  .m-op { margin: 0 0.22em; font-style: normal; color: #cbd5e1; }
  .m-frac {
    display: inline-flex;
    flex-direction: column;
    align-items: center;
    vertical-align: middle;
    margin: 0 0.22em;
    line-height: 1.15;
    font-size: 0.92em;
  }
  .m-num {
    display: block;
    padding: 0 5px 2px;
    border-bottom: 1.35px solid currentColor;
    text-align: center;
  }
  .m-den { display: block; padding: 2px 5px 0; text-align: center; }
  .m-sqrt {
    display: inline-flex;
    align-items: stretch;
    vertical-align: middle;
    margin: 0 0.14em;
  }
  .m-root-idx {
    font-size: 0.62em;
    align-self: flex-start;
    margin-right: -2px;
    transform: translateY(-0.12em);
  }
  .m-rad-svg {
    width: 0.74em;
    height: auto;
    flex-shrink: 0;
    color: currentColor;
    display: block;
    overflow: visible;
  }
  .m-radicand {
    display: inline-block;
    border-top: 1.35px solid currentColor;
    padding: 2px 5px 0 3px;
    line-height: 1.2;
  }
  .m-sup .m-op, .m-sub .m-op, .m-subsup .m-op, .m-bigop-up .m-op, .m-bigop-lo .m-op {
    margin: 0 0.07em;
  }
  .m-bigop {
    display: inline-flex;
    flex-direction: column;
    align-items: center;
    vertical-align: middle;
    margin: 0 0.22em;
    line-height: 1.05;
  }
  .m-bigop-sym { font-size: 1.48em; line-height: 1; color: #e2e8f0; }
  .m-bigop-up, .m-bigop-lo { font-size: 0.64em; line-height: 1.12; color: #cbd5e1; }
  .m-sup, .m-sub { font-size: 0.72em; line-height: 0; }
  .m-subsup {
    display: inline-flex;
    flex-direction: column;
    align-items: flex-start;
    vertical-align: middle;
    margin-left: 1px;
    line-height: 1.05;
    font-size: 0.68em;
  }
  .m-over { display: inline-block; border-top: 1.2px solid currentColor; padding-top: 1px; }
  .m-under { display: inline-block; border-bottom: 1.2px solid currentColor; padding-bottom: 1px; }
  .m-accent {
    position: relative;
    display: inline-flex;
    flex-direction: column;
    align-items: center;
    line-height: 1;
  }
  .m-accent-mark { font-size: 0.72em; line-height: 0.55; margin-bottom: 1px; }
  .m-mat-wrap {
    display: inline-flex;
    align-items: center;
    vertical-align: middle;
    gap: 3px;
    margin: 0 4px;
  }
  .m-delim {
    font-size: 1.55em;
    line-height: 1;
    font-weight: 300;
    color: #cbd5e1;
    transform: scaleY(1.3);
  }
  .m-mat { display: inline-table; border-collapse: collapse; vertical-align: middle; }
  .m-mat td { padding: 2px 8px; text-align: center; }
  .m-mat.m-cases td { text-align: left; padding: 2px 7px; }
  .m-aligned { display: inline-table; border-collapse: collapse; margin: 0 auto; }
  .m-aligned td { padding: 3px 4px; text-align: left; }
  .m-aligned td:first-child { text-align: right; }

  /* Attached Photo inside Chat Stream Bubble */
  .bubble-img {
    display: block; max-width: 240px; max-height: 180px; border-radius: 8px;
    margin-bottom: 8px; border: 1px solid var(--border-strong); object-fit: cover; background: #0c0e11;
  }

  /* 1-Click Split Pill ([ ||| Live | sliders ]) in Composer Bottom Right */
  .live-split {
    display: inline-flex; align-items: center; height: 36px; border-radius: 10px;
    background: #141923; border: 1px solid var(--border-strong); overflow: hidden;
    transition: border-color .15s, background .15s;
  }
  .live-split:hover { border-color: #465366; }
  .live-main {
    display: inline-flex; align-items: center; gap: 7px; height: 100%;
    padding: 0 13px; border: none; background: transparent;
    color: var(--text); font-size: 13px; font-weight: 500; cursor: pointer;
    transition: background .14s;
  }
  .live-main:hover { background: var(--surface-hover); }
  .live-caret {
    display: inline-flex; align-items: center; justify-content: center;
    width: 34px; height: 100%; border: none; border-left: 1px solid var(--border);
    background: transparent; color: var(--muted); cursor: pointer; padding: 0;
    transition: background .14s, color .14s;
  }
  .live-caret:hover, .live-caret.open { background: var(--surface-hover); color: var(--text); }

  /* Floating Live Capsule (mounted 10px above .composer ONLY when Live is active) */
  @keyframes felsicPulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.4; }
  }
  .live-capsule {
    display: flex; align-items: center; justify-content: space-between; gap: 10px 12px;
    min-height: 56px; padding: 10px 14px 10px 16px; margin-bottom: 10px; border-radius: 16px;
    background: linear-gradient(180deg, #181d27)FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW( 0%, #131720 100%);
    border: 1px solid rgba(255, 255, 255, 0.09);
    box-shadow: 0 14px 36px rgba(0, 0, 0, 0.42); flex-wrap: wrap;
  }
  .live-capsule.sharing { border-color: rgba(52, 211, 153, 0.34); }
  .lc-left { display: flex; align-items: center; gap: 10px; min-width: 0; overflow: hidden; flex: 1 1 150px; }
  .lc-right { display: flex; align-items: center; gap: 7px; flex: 0 1 auto; max-width: 100%; min-width: 0; flex-wrap: wrap; }
  .lc-divider { width: 1px; height: 22px; background: rgba(255, 255, 255, 0.10); margin: 0 2px; flex-shrink: 0; }
  .lc-dot {
    width: 8px; height: 8px; border-radius: 50%; background: var(--green); flex-shrink: 0;
    animation: felsicPulse 1.8s ease-in-out infinite;
  }
  .live-capsule.speaking .lc-dot, .screen-overlay.speaking .lc-dot { background: var(--cyan); }
  .live-capsule.muted .lc-dot, .screen-overlay.muted .lc-dot { background: var(--amber); animation: none; }
  .cv-eq { display: inline-flex; align-items: center; gap: 2.5px; height: 16px; width: 18px; justify-content: center; flex-shrink: 0; }
  .cv-eq i { display: block; width: 2.5px; height: 4px; background: var(--text); border-radius: 2px; transition: height .08s ease; }
  .live-capsule.speaking .cv-eq i, .screen-overlay.speaking .cv-eq i { background: var(--cyan); }
  .live-capsule.muted .cv-eq i, .screen-overlay.muted .cv-eq i { background: var(--muted); }
  .cv-state { font-size: 13px; font-weight: 500; color: var(--text); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

  /* Teams-style Split Controls ([Mic | v], [Cam | v]) */
  .cv-split {
    display: inline-flex; align-items: center; height: 36px; border-radius: 10px;
    background: #1b212c; border: 1px solid var(--border-strong);
    transition: background .15s, border-color .15s;
  }
  .cv-split:hover { border-color: #455164; }
  .cv-split.cam-on { background: #142837; border-color: #255570; }
  .cv-split.muted-on { background: #301a1e; border-color: #6b2d34; }
  .cv-split-main {
    display: inline-flex; align-items: center; justify-content: center;
    width: 38px; height: 100%; border: none; border-radius: 9px 0 0 9px; background: transparent;
    color: var(--text); cursor: pointer; padding: 0; transition: background .14s;
  }
  .cv-split-main:hover { background: rgba(255, 255, 255, 0.06); }
  .cv-split.cam-on .cv-split-main:hover, .cv-split.cam-on .cv-split-caret:hover { background: rgba(56, 189, 248, 0.16); }
  .cv-split.muted-on .cv-split-main:hover, .cv-split.muted-on .cv-split-caret:hover { background: rgba(248, 113, 113, 0.16); }
  .cv-split.cam-on .cv-split-main, .cv-split.cam-on .cv-split-caret { color: var(--cyan); }
  .cv-split.muted-on .cv-split-main, .cv-split.muted-on .cv-split-caret { color: #fca5a5; }
  .cv-split-caret {
    display: inline-flex; align-items: center; justify-content: center;
    width: 28px; height: 100%; border: none; border-radius: 0 9px 9px 0;
    border-left: 1px solid rgba(255, 255, 255, 0.08);
    background: transparent; color: var(--muted); cursor: pointer; padding: 0;
    transition: background .14s, color .14s;
  }
  .cv-split-caret:hover, .cv-split-caret.open { background: rgba(255, 255, 255, 0.06); color: var(--text); }
  .chev-ico { transition: transform .18s ease; display: block; }
  .cv-split-caret.open .chev-ico { transform: rotate(180deg); }
  .cv-split-main:focus-visible, .cv-split-caret:focus-visible,
  .cv-icon-btn:focus-visible, .cv-btn:focus-visible,
  .cv-dev-row:focus-visible, .cv-star-btn:focus-visible,
  .so-icon-btn:focus-visible, .so-btn:focus-visible,
  .live-main:focus-visible, .live-caret:focus-visible,
  .send-btn:focus-visible {
    outline: 2px solid var(--cyan); outline-offset: 2px;
  }

  .cv-icon-btn {
    width: 36px; height: 36px; border-radius: 10px; border: 1px solid var(--border-strong);
    background: #1b212c; color: var(--text); cursor: pointer;
    display: inline-flex; align-items: center; justify-content: center; padding: 0;
    transition: background .15s, border-color .15s, color .15s;
  }
  .cv-icon-btn:hover, .cv-icon-btn.open { background: #232b39; border-color: #455164; }
  .cv-icon-btn.sm { width: 32px; height: 32px; border-radius: 8px; border: none; background: transparent; color: var(--muted); }
  .cv-icon-btn.sm:hover { background: rgba(255, 255, 255, 0.07); color: var(--text); }
  .cv-icon-btn.cam-on { background: #142837; color: var(--cyan); border-color: #255570; }
  .cv-icon-btn.cam-on:hover { background: #1a3548; border-color: #306d8f; }
  .cv-icon-btn.screen-on { background: #132a21; color: #4ade80; border-color: #215943; }
  .cv-icon-btn.screen-on:hover { background: #18362a; border-color: #2d7358; }
  .cv-icon-btn.muted-on { background: #301a1e; color: #fca5a5; border-color: #6b2d34; }
  .cv-icon-btn.muted-on:hover { background: #3d2126; border-color: #873a43; }

  .cv-btn {
    display: inline-flex; align-items: center; justify-content: center; gap: 7px;
    height: 36px; padding: 0 14px; border-radius: 10px; border: 1px solid var(--border-strong);
    background: #1b212c; color: var(--text); font-size: 13px; font-weight: 500;
    cursor: pointer; white-space: nowrap; transition: background .15s, border-color .15s, color .15s, opacity .15s;
  }
  .cv-btn:hover { background: #232b39; border-color: #455164; }
  .cv-btn.cam-on { background: #142837; color: var(--cyan); border-color: #255570; }
  .cv-btn.interrupt.idle { background: rgba(255, 255, 255, 0.03); color: #b2bdce; border-color: var(--border-strong); }
  .cv-btn.interrupt.idle:hover { color: var(--text); background: #232b39; border-color: #455164; }
  .cv-btn.interrupt.speaking { background: #2f2312; color: #fbbf24; border-color: #7c591e; }
  .cv-btn.interrupt.speaking:hover { background: #3d2e17; border-color: #a37426; }
  .cv-btn.stop { background: #b92b3a; color: #ffffff; border-color: #d63d4d; font-weight: 600; }
  .cv-btn.stop:hover { background: #cf3444; border-color: #e65160; }

  @media (max-width: 760px) {
    .live-capsule { flex-direction: column; align-items: stretch; padding: 12px 14px; gap: 10px; }
    .lc-left { flex: 0 0 auto; }
    .lc-right { justify-content: space-between; width: 100%; }
    .lc-divider { display: none; }
  }
  @media (max-width: 520px) {
    #cvInterruptTxt { display: none; }
    #cvInterruptBtn { width: 36px; padding: 0; }
  }

  /* Quick Device Picker Popover ([Cam v] & [Mic v]) */
  .cv-quick-pop {
    position: fixed; right: 16px; bottom: 88px;
    width: min(356px, calc(100vw - 24px)); max-width: calc(100vw - 24px);
    max-height: min(460px, calc(100vh - 96px));
    display: flex; flex-direction: column; overflow: hidden;
    background: #141922; border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 16px; box-shadow: 0 22px 54px rgba(0, 0, 0, 0.62); z-index: 65;
  }
  .cv-quick-body {
    padding: 12px 14px; display: flex; flex-direction: column; gap: 10px;
    overflow-y: auto; flex: 1; min-height: 0;
    scrollbar-width: thin; scrollbar-color: #2f3744 transparent;
  }
  .cv-quick-foot-wrap {
    padding: 12px 16px; border-top: 1px solid rgba(255, 255, 255, 0.07);
    background: #11151d; display: flex; flex-direction: column; gap: 8px; flex-shrink: 0;
  }
  .cv-quick-group { display: flex; flex-direction: column; gap: 4px; }
  .cv-quick-sec { font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; color: var(--muted); padding: 4px 6px 2px; }
  .cv-quick-status {
    font-size: 12px; color: var(--green); padding: 8px 11px; border-radius: 9px;
    background: #12261e; border: 1px solid #1f4d3b;
  }
  .cv-quick-status.err { color: #fca5a5; background: #2b181b; border-color: #59262c; }
  .cv-dev-row {
    display: flex; align-items: center; gap: 10px; width: 100%; min-height: 40px;
    padding: 8px 12px; border-radius: 10px; border: 1px solid transparent;
    background: transparent; color: var(--text); font-size: 13px; text-align: left;
    cursor: pointer; transition: background .14s, border-color .14s;
  }
  .cv-dev-row:hover { background: rgba(255, 255, 255, 0.05); }
  .cv-dev-row.selected { background: #142536; border-color: #255570; color: #f4f8fc; }
  .cv-dev-radio {
    width: 15px; height: 15px; border-radius: 50%; border: 1.5px solid var(--border-strong);
    flex-shrink: 0; display: inline-flex; align-items: center; justify-content: center;
  }
  .cv-dev-row.selected .cv-dev-radio { border-color: var(--cyan); }
  .cv-dev-row.selected .cv-dev-radio::after {
    content: ""; width: 7px; height: 7px; border-radius: 50%; background: var(--cyan);
  }
  .cv-dev-name { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .cv-dev-badge {
    font-size: 10.5px; font-weight: 600; padding: 2px 8px; border-radius: 99px;
    background: rgba(56, 189, 248, 0.14); color: var(--cyan); flex-shrink: 0;
  }
  .cv-star-btn {
    width: 34px; height: 34px; border-radius: 9px; border: 1px solid transparent; background: transparent;
    color: var(--muted); cursor: pointer; flex-shrink: 0;
    display: inline-flex; align-items: center; justify-content: center;
    transition: background .14s, color .14s, border-color .14s;
  }
  .cv-star-btn:hover { background: rgba(255, 255, 255, 0.06); color: #fbbf24; }
  .cv-star-btn.is-def { color: #fbbf24; }
  .cv-quick-empty { font-size: 12.5px; color: var(--muted); padding: 8px 10px; line-height: 1.45; }
  .cv-quick-foot {
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
  }
  .cv-quick-foot .cv-btn { width: 100%; }

  /* Docked Side-by-Side Media Frame (Screen + optional Cam PiP) */
  .cv-cam-frame.has-both #cvVideoPreview {
    position: absolute; right: 5px; bottom: 5px; width: 52px; height: 32px;
    border-radius: 6px; border: 1.5px solid rgba(56, 189, 248, 0.65); z-index: 2;
  }

  /* Pretty Floating Screen-Share Overlay Bar (Tauri always-on-top OR draggable web bar below topbar) */
  .screen-overlay {
    position: fixed; top: 72px; left: 50%; transform: translateX(-50%);
    z-index: 58; display: flex; flex-direction: column; align-items: center; gap: 8px;
    max-width: calc(100vw - 24px); user-select: none;
  }
  @media (max-width: 900px) {
    .screen-overlay { top: 62px; }
  }
  .screen-overlay.dragged { transform: none; }
  .so-pill {
    display: flex; align-items: center; gap: 10px; min-height: 50px; max-width: 100%;
    padding: 7px 11px 7px 14px; border-radius: 16px; background: rgba(18, 23, 32, 0.96);
    border: 1px solid rgba(255, 255, 255, 0.10); border-top: 1.5px solid rgba(56, 189, 248, 0.56);
    box-shadow: 0 18px 44px rgba(0, 0, 0, 0.56); backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
  }
  .screen-overlay.speaking .so-pill { border-top-color: var(--cyan); }
  .so-left {
    display: flex; align-items: center; gap: 8px; cursor: grab; padding-right: 4px;
    min-width: 0; touch-action: none;
  }
  .so-left:active { cursor: grabbing; }
  .so-grip { color: #647187; display: inline-flex; align-items: center; flex-shrink: 0; }
  .so-state { font-size: 13px; font-weight: 500; color: #f0f6fc; white-space: nowrap; max-width: 175px; overflow: hidden; text-overflow: ellipsis; }
  .so-actions { display: flex; align-items: center; gap: 6px; flex-shrink: 0; }
  @media (max-width: 780px) {
    body:not(.overlay-only) .so-pill { flex-wrap: wrap; justify-content: center; row-gap: 8px; padding: 10px 12px; }
    body:not(.overlay-only) .so-actions { flex-wrap: wrap; justify-content: center; flex-shrink: 1; }
  }
  .screen-overlay.collapsed .so-actions { display: none; }
  .screen-overlay.collapsed .so-caption,
  .screen-overlay.collapsed .so-preview { display: none !important; }
  .so-icon-btn {
    width: 34px; height: 34px; border-radius: 10px; border: 1px solid #293242;
    background: #1a202c; color: var(--text); cursor: pointer;
    display: inline-flex; align-items: center; justify-content: center; padding: 0;
    transition: background .14s, border-color .14s, color .14s, opacity .14s;
  }
  .so-icon-btn:hover { backgr)FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW(ound: #242c3b; border-color: #3d4a60; }
  .so-icon-btn.sm { width: 32px; height: 32px; border-radius: 9px; border: none; background: transparent; color: var(--muted); flex-shrink: 0; }
  .so-icon-btn.sm:hover { color: var(--text); background: rgba(255, 255, 255, 0.07); }
  .so-collapse-ico { transition: transform .18s ease; display: block; }
  .screen-overlay.collapsed .so-collapse-ico { transform: rotate(180deg); }
  .so-icon-btn.cam-on { background: #142837; color: var(--cyan); border-color: #255570; }
  .so-icon-btn.cam-on:hover { background: #1a3548; border-color: #306d8f; }
  .so-icon-btn.muted-on { background: #301a1e; color: #fca5a5; border-color: #6b2d34; }
  .so-icon-btn.muted-on:hover { background: #3d2126; border-color: #873a43; }
  .so-icon-btn.interrupt.idle { color: #b2bdce; }
  .so-icon-btn.interrupt.idle:hover { color: var(--text); background: #242c3b; }
  .so-icon-btn.interrupt.speaking { background: #2f2312; color: #fbbf24; border-color: #7c591e; }
  .so-icon-btn.interrupt.speaking:hover { background: #3d2e17; border-color: #a37426; }
  .so-icon-btn.preview-on { background: #142837; color: var(--cyan); border-color: #255570; }
  .so-icon-btn.preview-on:hover { background: #1a3548; border-color: #306d8f; }
  .so-btn {
    height: 34px; padding: 0 12px; border-radius: 10px; border: 1px solid #2c3648;
    background: #1c2330; color: var(--text); font-size: 12.5px; font-weight: 500;
    cursor: pointer; white-space: nowrap; display: inline-flex; align-items: center; gap: 5px;
    transition: background .14s, border-color .14s;
  }
  .so-btn:hover { background: #252e3f; border-color: #404f69; }
  .so-btn.stop { background: #b92b3a; color: #ffffff; border-color: #d63d4d; font-weight: 600; }
  .so-btn.stop:hover { background: #cf3444; border-color: #e65160; }
  .so-caption {
    max-width: min(560px, 100%); padding: 8px 14px; border-radius: 12px;
    background: rgba(15, 19, 27, 0.94); border: 1px solid rgba(255, 255, 255, 0.09);
    color: #e2e8f0; font-size: 12.5px; line-height: 1.4;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.46);
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    transition: opacity .25s ease;
  }
  .so-caption.faded { opacity: 0.45; }
  .so-caption:hover { opacity: 1; }
  .so-preview {
    width: 248px; border-radius: 14px; overflow: hidden;
    background: #0e1218; border: 1px solid rgba(255, 255, 255, 0.10);
    box-shadow: 0 16px 38px rgba(0, 0, 0, 0.54);
  }
  .so-preview-head {
    display: flex; align-items: center; justify-content: space-between;
    padding: 6px 8px 6px 12px; background: #141922; border-bottom: 1px solid #202630;
    font-size: 11.5px; font-weight: 600; color: var(--muted);
  }
  .so-preview-img { display: block; width: 100%; height: 138px; object-fit: contain; background: #0c0e11; }

  /* Standalone Tauri Overlay Window (?overlay=1) & Document PiP */
  body.overlay-only {
    background: #0c0e11 !important; overflow: auto !important; display: flex !important;
    align-items: flex-start !important; justify-content: center !important; padding: 6px !important;
  }
  body.overlay-only .sidebar,
  body.overlay-only .main-wrap,
  body.overlay-only .auth-overlay { display: none !important; }
  body.overlay-only .screen-overlay {
    position: static !important; top: auto !important; transform: none !important; max-width: 100% !important;
  }

  /* Transient Error Notice Pill */
  .cv-notice {
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    padding: 10px 10px 10px 14px; margin-bottom: 10px; border-radius: 12px;
    background: #2b181b; border: 1px solid #59262c; color: #fca5a5; font-size: 12.5px; line-height: 1.4;
  }
  .cv-notice > span { min-width: 0; overflow-wrap: anywhere; }

  /* Docked Side-by-Side Webcam inside Composer Body */
  .cv-cam-dock {
    width: 176px; flex-shrink: 0; padding: 14px 0 10px 14px;
    display: flex; flex-direction: column; gap: 8px;
  }
  .cv-cam-frame {
    position: relative; width: 162px; height: 92px; border-radius: 10px;
    overflow: hidden; background: #090b0e; border: 1px solid var(--border-strong);
  }
  .cv-video { width: 100%; height: 100%; object-fit: cover; display: block; }
  .cv-cam-pill {
    position: absolute; top: 6px; left: 6px; max-width: calc(100% - 36px);
    display: inline-flex; align-items: center; gap: 5px;
    padding: 3px 7px; border-radius: 99px; font-size: 9.5px; font-weight: 600;
    background: rgba(12, 14, 17, 0.84); color: var(--text); letter-spacing: 0.3px;
  }
  #cvCamStatus { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .cv-cam-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--muted); display: inline-block; flex-shrink: 0; }
  .cv-cam-dock.streaming .cv-cam-dot { background: var(--green); }
  .cv-cam-close {
    position: absolute; top: 5px; right: 5px; width: 26px; height: 26px; border-radius: 8px;
    border: none; background: rgba(12, 14, 17, 0.82); color: var(--text);
    cursor: pointer; line-height: 1;
    display: inline-flex; align-items: center; justify-content: center;
    transition: background .14s, color .14s;
  }
  .cv-cam-close:hover { background: rgba(185, 43, 58, 0.92); color: #ffffff; }
  .cv-snap-btn {
    width: 162px; height: 30px; border-radius: 8px; border: 1px solid var(--border-strong);
    background: var(--canvas); color: var(--text); font-size: 12px; font-weight: 500;
    cursor: pointer; display: inline-flex; align-items: center; justify-content: center; gap: 6px;
    transition: background .14s, border-color .14s;
  }
  .cv-snap-btn:hover { background: var(--surface-hover); border-color: #455164; }
  @media (max-width: 560px) {
    .composer-body { flex-direction: column; align-items: stretch; }
    .cv-cam-dock { width: 100%; padding: 14px 14px 0; flex-direction: row; align-items: center; }
    .cv-snap-btn { width: auto; padding: 0 12px; height: 34px; }
  }

  /* Floating Audio & Camera Settings Popover (viewport-clamped fixed, 0px layout shift) */
  .cv-popover {
    position: fixed; right: 16px; bottom: 88px;
    width: min(390px, calc(100vw - 24px)); max-width: calc(100vw - 24px);
    max-height: min(540px, calc(100vh - 96px));
    display: flex; flex-direction: column; overflow: hidden;
    background: #141922; border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 16px; box-shadow: 0 22px 54px rgba(0, 0, 0, 0.62); z-index: 60;
  }
  .cv-pop-head {
    display: flex; align-items: center; justify-content: space-between;
    padding: 15px 14px 14px 18px; border-bottom: 1px solid rgba(255, 255, 255, 0.07);
    font-size: 14px; font-weight: 600; color: var(--text); flex-shrink: 0;
  }
  .cv-pop-body {
    padding: 16px 18px 18px; display: flex; flex-direction: column; gap: 15px;
    overflow-y: auto; flex: 1; min-height: 0;
    scrollbar-width: thin; scrollbar-color: #2f3744 transparent;
  }
  .cv-field label { display: block; font-size: 12px; font-weight: 500; color: #9aa5b6; margin-bottom: 6px; }
  .cv-field select, .cv-field input {
    width: 100%; height: 38px; background: var(--canvas); color: var(--text);
    border: 1px solid var(--border-strong); border-radius: 10px; padding: 0 12px; font-size: 13px;
    transition: border-color .14s, box-shadow .14s;
  }
  .cv-field select:focus, .cv-field input:focus {
    outline: none; border-color: var(--cyan); box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.18);
  }
  .cv-field select {
    appearance: none; -webkit-appearance: none; -moz-appearance: none;
    padding-right: 34px; line-height: 36px;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 12 12'%3E%3Cpath d='M2.5 4.25L6 7.75l3.5-3.5' stroke='%239aa4b2' stroke-width='1.6' stroke-linecap='round' stroke-linejoin='round' fill='none'/%3E%3C/svg%3E");
    background-repeat: no-repeat; background-position: right 11px center;
  }
  .cv-field select option { background: #14181f; color: var(--text); }
  .cv-inline-row { display: flex; gap: 8px; align-items: center; }
  .cv-inline-row select { flex: 1; min-width: 0; }
  .cv-inline-row .cv-btn { height: 38px; padding: 0 14px; flex-shrink: 0; }
  .cv-adv { border-top: 1px solid rgba(255, 255, 255, 0.07); padding-top: 12px; }
  .cv-adv summary {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    list-style: none; padding: 4px 0;
    font-size: 12.5px; font-weight: 500; color: var(--muted); cursor: pointer; user-select: none;
  }
  .cv-adv summary::-webkit-details-marker { display: none; }
  .cv-adv summary:hover { color: var(--text); }
  .cv-adv-chev { transition: transform .18s ease; flex-shrink: 0; }
  .cv-adv[open] .cv-adv-chev { transform: rotate(180deg); }
  .cv-adv-stack { display: flex; flex-direction: column; gap: 12px; margin-top: 12px; }
  .cv-pop-status {
    font-size: 12px; color: var(--green); padding: 8px 11px; border-radius: 9px;
    background: #12261e; border: 1px solid #1f4d3b;
  }
  .cv-pop-status.err { color: #fca5a5; background: #2b181b; border-color: #59262c; }

  /* Network Endpoints (Workstation / LAN) in Models View */
  .ep-form-card { margin-bottom: 16px; }
  .ep-form-grid {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-top: 12px;
  }
  @media (max-width: 760px) { .ep-form-grid { grid-template-columns: 1fr; } }
  .ep-form-grid label { display: block; font-size: 12px; color: var(--muted); margin-bottom: 5px; }
  .ep-input {
    width: 100%; height: 38px; background: var(--canvas); color: var(--text);
    border: 1px solid var(--border-strong); border-radius: 10px; padding: 0 12px; font-size: 13px;
  }
  select.ep-input {
    appearance: none; -webkit-appearance: none; -moz-appearance: none;
    padding-right: 34px; line-height: 36px;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 12 12'%3E%3Cpath d='M2.5 4.25L6 7.75l3.5-3.5' stroke='%239aa4b2' stroke-width='1.6' stroke-linecap='round' stroke-linejoin='round' fill='none'/%3E%3C/svg%3E");
    background-repeat: no-repeat; background-position: right 11px center;
  }
  select.ep-input option { background: #14181f; color: var(--text); }
  .ep-form-foot {
    display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap; margin-top: 12px;
  }
  .ep-actions { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 10px; }
  .pill-btn.danger { color: #fca5a5; border-color: #59262c; }
  .pill-btn.danger:hover { background: #2b181b; }

.think-box {
  margin: 0 0 8px;
  padding: 6px 10px;
  border-radius: 10px;
  border: 1px solid var(--border);
  background: rgba(255, 255, 255, 0.03);
  font-size: 12px;
  color: var(--muted);
}
.think-box > summary {
  cursor: pointer;
  user-select: none;
  font-weight: 500;
  color: var(--muted);
}
.think-box[open] > summary {
  margin-bottom: 6px;
}
.think-body {
  white-space: pre-wrap;
  word-break: break-word;
  line-height: 1.45;
  max-height: 220px;
  overflow-y: auto;
}
</style>
</head>
<body>

<aside class="sidebar" id="sidebar">
  <div class="sb-top">
    <a class="brand" href="#home" id="brandHome">
      <img src="/assets/felsic-logo.png" alt="Felsic" data-logo="1" />
      <strong>Felsic</strong>
    </a>
    <button class="icon-btn" id="closeSbBtn" title="Toggle sidebar" aria-label="Toggle sidebar">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="18" height="18" rx="3"></rect><line x1="9" y1="3" x2="9" y2="21"></line></svg>
    </button>
  </div>

  <button class="new-btn" id="newSessionBtn">+ New creation</button>

  <div class="sb-label">Recent</div>
  <div class="sb-history" id="historyList"></div>

  <div class="sb-bottom">
    <button class="status-card expert-only" id="sbGpuCard">
      <div class="sc-title">
        <span id="sbGpuTitle">GPU Stat)FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW(us</span>
        <span class="dot" id="sbDot"></span>
      </div>
      <div class="sc-sub" id="sbGpuSub">Connecting...</div>
    </button>
    <button class="nav-item" data-view="models">&#9635; Models</button>
    <button class="nav-item expert-only" data-view="tasks">&#9719; Tasks</button>
    <button class="nav-item expert-only" data-view="monitor">&#9673; Monitor</button>
    <button type="button" class="expert-row" id="expertSwitch" role="switch" aria-checked="false" title="Show or hide GPU routing, advanced sliders, and task logs">
      <span>Expert mode</span>
      <span class="switch" aria-hidden="true"></span>
    </button>
  </div>
</aside>

<div class="main-wrap">
  <div class="shell">
    <header class="topbar">
      <div class="tb-left">
        <button class="icon-btn" id="openSbBtn" style="display:none" title="Toggle sidebar" aria-label="Toggle sidebar">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="18" height="18" rx="3"></rect><line x1="9" y1="3" x2="9" y2="21"></line></svg>
        </button>
        <span class="tb-title" id="topTitle">New creation</span>
      </div>
      <div class="tb-right">
        <button class="pill cross expert-only" id="gpuModePill" title="Parallel: 1 GPU chats, 1 GPU creates images. Combined: 2 GPUs together for 1 large model.">Parallel</button>
        <div class="lang-seg" id="langSeg" role="group" aria-label="Language">
          <button type="button" class="lang-seg-btn" data-lang="en" title="English" aria-label="English">EN</button>
          <button type="button" class="lang-seg-btn" data-lang="fr" title="Français" aria-label="Français">FR</button>
          <button type="button" class="lang-seg-btn" data-lang="es" title="Español" aria-label="Español">ES</button>
        </div>
        <select id="langSelect" class="sr-only" aria-hidden="true" tabindex="-1">
          <option value="en">EN</option>
          <option value="fr">FR</option>
          <option value="es">ES</option>
        </select>
      </div>
    </header>

    <!-- Main Unified Home / Stream View -->
    <div class="view" id="view-home">
      <div class="offline-banner hidden" id="offlineBanner">Local engine (<code>felsicd</code>) is not reachable on <code>127.0.0.1:8090</code>. Restart Felsic Studio to reconnect.</div>

      <div class="center-stage" id="centerStage">
        <div class="hero" id="hero">
          <img src="/assets/felsic-logo.png" alt="Felsic" data-logo="1" />
          <h1 id="heroTitle">What do you want to create?</h1>
          <p id="heroSub">Describe an image in plain words and press Enter.</p>
        </div>

        <div class="stream hidden" id="stream"></div>

        <div class="composer-outer">
          <div class="composer-anchor">
            <!-- 1. Floating Audio & Camera Settings Popover (viewport-clamped, 0px layout shift) -->
            <div class="cv-popover hidden" id="cvDrawer" role="dialog" aria-label="Audio &amp; Camera">
              <div class="cv-pop-head">
                <span id="cvPopTitle">Audio &amp; Camera</span>
                <button type="button" class="cv-icon-btn sm" id="cvPopCloseBtn" title="Close" aria-label="Close">
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>
                </button>
              </div>
              <div class="cv-pop-body">
                <div class="cv-field">
                  <label for="cvMicSel" id="cvMicLbl">Microphone</label>
                  <select id="cvMicSel"><option value="">System Default Mic</option></select>
                </div>
                <div class="cv-field">
                  <label for="cvSpkSel" id="cvSpkLbl">Headset</label>
                  <div class="cv-inline-row">
                    <select id="cvSpkSel"><option value="">System Default Headset</option></select>
                    <button type="button" class="cv-btn" id="cvTestSpkBtn">Test</button>
                  </div>
                </div>
                <div class="cv-field">
                  <label for="cvCamSel" id="cvCamLbl">Webcam</label>
                  <div class="cv-inline-row">
                    <select id="cvCamSel"><option value="">System Default Webcam</option></select>
                    <button type="button" class="cv-btn" id="cvCamPreviewBtn">Preview</button>
                  </div>
                </div>
                <div class="cv-pop-status hidden" id="cvPopStatus" role="status" aria-live="polite"></div>
                <details class="cv-adv" id="cvAdvDetails">
                  <summary><span id="cvAdvSummary">Advanced</span><svg class="cv-adv-chev" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 9 12 15 18 9"></polyline></svg></summary>
                  <div class="cv-adv-stack">
                    <div class="cv-field">
                      <label for="cvEngineSel" id="cvEngineLbl">Duplex Engine</label>
                      <select id="cvEngineSel">
                        <option value="local">Local Voice Bridge (Whisper + Piper)</option>
                        <option value="minicpm">MiniCPM-o 5.5 (Full-Duplex WS)</option>
                        <option value="custom">Custom WS...</option>
                      </select>
                    </div>
                    <div class="cv-field">
                      <label for="cvLangSel" id="cvLangLbl">Voice Language</label>
                      <select id="cvLangSel">
                        <option value="fr">Français</option>
                        <option value="en">English</option>
                        <option value="es">Español</option>
                      </select>
                    </div>
                    <div class="cv-field">
                      <label for="cvWsUrl" id="cvWsLbl">Duplex WS URL</label>
                      <input id="cvWsUrl" type="text" placeholder="ws://127.0.0.1:8080/backend" />
                    </div>
                    <div class="cv-field">
                      <label for="cvHeavySel" id="cvHeavyLbl">Heavy Model Escalation</label>
                      <select id="cvHeavySel"><option value="">None (Fast model only)</option></select>
                    </div>
                  </div>
                </details>
              </div>
            </div>

            <!-- 1b. Quick Device Picker Popover (Camera w/ Default star OR Mic/Headset hot-swap, 0px layout shift) -->
            <div class="cv-quick-pop hidden" id="cvQuickPop" role="dialog" aria-label="Device selector">
              <div class="cv-pop-head">
                <span id="cvQuickTitle">Camera</span>
                <button type="button" class="cv-icon-btn sm" id="cvQuickCloseBtn" title="Close" aria-label="Close">
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>
                </button>
              </div>
              <div class="cv-quick-body" id="cvQuickBody"></div>
              <div class="cv-quick-foot-wrap hidden" id="cvQuickFoot"></div>
            </div>

            <!-- 2. Transient Inline Notice -->
            <div class="cv-notice hidden" id="cvNotice" role="alert">
              <span id="cvNoticeText"></span>
              <button type="button" class="cv-icon-btn sm" id="cvNoticeCloseBtn" title="Close" aria-label="Close">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>
              </button>
            </div>

            <!-- 3. Teams-like Floating Live Call Bar (Voice-only default; mounted 10px above .composer when Live is active) -->
            <div class="live-capsule hidden" id="chatVoiceBar" role="region" aria-label="Live Duplex controls">
              <div class="lc-left">
                <span class="lc-dot" id="cvLiveDot" aria-hidden="true"></span>
                <span class="cv-eq" id="cvEq" aria-hidden="true"><i></i><i></i><i></i><i></i></span>
                <span class="cv-state" id="cvStateLabel" aria-live="polite">Listening &middot; Voice</span>
              </div>
              <div class="lc-right">
                <div class="cv-split" id="cvMicSplit">
                  <button type="button" class="cv-split-main" id="cvMuteBtn" aria-pressed="false" title="Mute mic" aria-label="Mute mic">
                    <svg class="ico-mic" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="2" width="6" height="12" rx="3"></rect><path d="M5 10a7 7 0 0 0 14 0"></path><line x1="12" y1="19" x2="12" y2="22"></line></svg>
                    <svg class="ico-mic-off hidden" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="2" y1="2" x2="22" y2="22"></line><path d="M18.89 13.23A7.12 7.12 0 0 0 19 10"></path><path d="M5 10a7 7 0 0 0 12 5"></path><path d="M15 9.34V5a3 3 0 0 0-5.68-1.33"></path><path d="M9 9v3a3 3 0 0 0 5.12 2.12"></path><line x1="12" y1="19" x2="12" y2="22"></line></svg>
                  </button>
                  <button type="button" class="cv-split-caret" id="cvMicMenuBtn" aria-expanded="false" title="Choose microphone &amp; headset" aria-label="Choose microphone &amp; headset">
                    <svg class="chev-ico" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 9 12 15 18 9"></polyline></svg>
                  </button>
                </div>
                <div class="cv-split" id="cvCamSplit">
                  <button type="button" class="cv-split-main" id="cvCamBtn" aria-pressed="false" title="Turn camera on" aria-label="Turn camera on">
                    <svg class="ico-cam hidden" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="23 7 16 12 23 17 23 7"></polygon><rect x="1" y="5" width="15" height="14" rx="2" ry="2"></rect></svg>
                    <svg class="ico-cam-off" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="2" y1="2" x2="22" y2="22"></line><path d="M16 16v1a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2h2"></path><path d="M10.66 5H14a2 2 0 0 1 2 2v3.34l7-4.34v11l-3.4-2.11"></path></svg>
                  </button>
                  <button type="button" class="cv-split-caret" id="cvCamMenuBtn" aria-expanded="false" title="Choose camera &amp; default" aria-label="Choose camera &amp; default">
                    <svg class="chev-ico" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 9 12 15 18 9"></polyline></svg>
                  </button>
                </div>
                <button type="button" class="cv-icon-btn" id="cvScreenBtn" aria-pressed="false" title="Share screen" ari)FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW(a-label="Share screen">
                  <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="3" width="20" height="14" rx="2"></rect><line x1="8" y1="21" x2="16" y2="21"></line><line x1="12" y1="17" x2="12" y2="21"></line><polyline points="9 10 12 7 15 10"></polyline><line x1="12" y1="7" x2="12" y2="14"></line></svg>
                </button>
                <button type="button" class="cv-btn interrupt idle" id="cvInterruptBtn" title="Interrupt model immediately (or just speak)">
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M18 11V6a2 2 0 0 0-4 0"></path><path d="M14 10V4a2 2 0 0 0-4 0v6"></path><path d="M10 10.5V6a2 2 0 0 0-4 0v8"></path><path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2a8 8 0 0 1-7-4l-2.5-4.3a2 2 0 0 1 3.4-2L8 15"></path></svg>
                  <span id="cvInterruptTxt">Interrupt</span>
                </button>
                <button type="button" class="cv-icon-btn" id="cvCfgBtn" aria-expanded="false" title="Duplex settings" aria-label="Duplex settings">
                  <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="4" y1="6" x2="20" y2="6"></line><circle cx="9" cy="6" r="2"></circle><line x1="4" y1="12" x2="20" y2="12"></line><circle cx="15" cy="12" r="2"></circle><line x1="4" y1="18" x2="20" y2="18"></line><circle cx="11" cy="18" r="2"></circle></svg>
                </button>
                <span class="lc-divider" aria-hidden="true"></span>
                <button type="button" class="cv-btn stop" id="cvStartBtn" title="End live call">
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M22 16.92v3a2 2 0 0 1-2.18 2 19.79 19.79 0 0 1-8.63-3.07 19.5 19.5 0 0 1-6-6 19.79 19.79 0 0 1-3.07-8.67A2 2 0 0 1 4.11 2h3a2 2 0 0 1 2 1.72c.12.96.36 1.9.7 2.81a2 2 0 0 1-.45 2.11L8.09 9.91a16 16 0 0 0 6 6l1.27-1.27a2 2 0 0 1 2.11-.45c.91.34 1.85.58 2.81.7A2 2 0 0 1 22 16.92z" transform="rotate(135 12 12)"></path></svg>
                  <span id="cvStartTxt">End</span>
                </button>
              </div>
            </div>

            <!-- 4. Main Composer Card -->
            <div class="composer">
              <div class="composer-top" id="composerTop">
                <div class="model-info">
                  <div class="model-badge" id="modelIcon">&#10022;</div>
                  <div class="model-meta">
                    <div class="model-title" id="modelTitle">Klein 9B</div>
                    <div class="seg-switch hidden" id="imageModelSwitch" role="group" aria-label="Image model">
                      <button type="button" class="seg-btn active" data-img-model="klein-9b">Klein 9B</button>
                      <button type="button" class="seg-btn" data-img-model="h3-image">H3 Image</button>
                    </div>
                    <div class="model-sub" id="modelSub">Fast local image generation</div>
                  </div>
                </div>
                <div class="top-actions">
                  <button class="gear-btn expert-only" id="advBtn" title="Advanced image options">&#9881;</button>
                  <button type="button" class="status-chip off" id="modelStatus">Checking…</button>
                </div>
              </div>

              <div class="adv-drawer hidden expert-only" id="advDrawer">
                <div><label>Width</label><input id="optW" type="number" value="512" step="64" min="256" max="1536" /></div>
                <div><label>Height</label><input id="optH" type="number" value="512" step="64" min="256" max="1536" /></div>
                <div><label>Steps</label><input id="optSteps" type="number" value="4" min="1" max="30" /></div>
                <div><label>Seed</label><input id="optSeed" type="number" value="42" /></div>
              </div>

              <div class="setup-callout hidden" id="setupCallout" role="status" aria-live="polite">
                <span class="setup-callout-msg" id="setupCalloutMsg"></span>
                <button type="button" class="pill-btn active setup-callout-btn" id="setupCalloutBtn">Open Models</button>
              </div>

              <div class="composer-body">
                <div class="cv-cam-dock hidden" id="cvCamDock">
                  <div class="cv-cam-frame">
                    <video id="cvScreenPreview" class="cv-video hidden" autoplay muted playsinline></video>
                    <video id="cvVideoPreview" class="cv-video" autoplay muted playsinline></video>
                    <canvas id="cvCanvas" class="hidden"></canvas>
                    <span class="cv-cam-pill" id="cvCamPill"><i class="cv-cam-dot"></i><span id="cvCamStatus">CAM</span></span>
                    <button type="button" class="cv-cam-close" id="cvStopCamBtn" title="Stop video source" aria-label="Stop video source">
                      <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>
                    </button>
                  </div>
                  <button type="button" class="cv-snap-btn" id="cvSnapBtn">
                    <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"></path><circle cx="12" cy="13" r="4"></circle></svg>
                    <span id="cvSnapTxt">Snap</span>
                  </button>
                </div>
                <div class="composer-input-col">
                  <div id="attachPreview" class="attach-preview hidden"></div>
                  <textarea id="promptInput" rows="2" placeholder="A cozy cabin in snowy mountains at sunset..."></textarea>
                </div>
              </div>

              <div class="composer-bot">
                <div class="mode-pills">
                  <button class="chip img-active" id="pillImage">Image</button>
                  <button class="chip" id="pillVideo">Video</button>
                  <button class="chip" id="pillChat">Chat</button>
                  <input type="file" id="imgFileInput" accept="image/png,image/jpeg,image/webp" class="hidden" />
                  <button type="button" class="chip icon-chip hidden" id="attachImgBtn" title="Attach image" aria-label="Attach image">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="18" height="18" rx="2" ry="2"></rect><circle cx="8.5" cy="8.5" r="1.5"></circle><polyline points="21 15 16 10 5 21"></polyline></svg>
                  </button>
                  <select class="chip" id="presetSelect" title="Image format">
                    <option value="512x512">Square · 512×512</option>
                    <option value="768x768">Square · 768×768</option>
                    <option value="1024x1024">Square · 1024×1024</option>
                    <option value="832x512">Landscape · 832×512</option>
                    <option value="512x832">Portrait · 512×832</option>
                  </select>
                  <select class="chip hidden" id="chatEndpointSelect" aria-label="Endpoint" title="Endpoint"></select>
                  <select class="chip hidden" id="chatModelSelect" aria-label="Chat model" title="Chat model"></select>
                </div>
                <div class="composer-actions">
                  <div class="live-split" id="liveSplitBtn">
                    <button type="button" class="live-main" id="liveLaunchBtn" title="Start Live Voice Duplex (Voice only by default; add screen or camera anytime)">
                      <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" aria-hidden="true"><line x1="4" y1="10" x2="4" y2="14"></line><line x1="9" y1="6" x2="9" y2="18"></line><line x1="15" y1="3" x2="15" y2="21"></line><line x1="20" y1="8" x2="20" y2="16"></line></svg>
                      <span id="liveLaunchTxt">Live</span>
                    </button>
                    <button type="button" class="live-caret" id="liveCfgBtn" aria-expanded="false" title="Audio, camera and duplex settings" aria-label="Audio, camera and duplex settings">
                      <svg class="chev-ico" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="4" y1="7" x2="20" y2="7"></line><circle cx="9" cy="7" r="2"></circle><line x1="4" y1="17" x2="20" y2="17"></line><circle cx="15" cy="17" r="2"></circle></svg>
                    </button>
                  </div>
                  <button class="send-btn" id="sendBtn" title="Send" aria-label="Send">
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="12" y1="19" x2="12" y2="5"></line><polyline points="5 12 12 5 19 12"></polyline></svg>
                  </button>
                </div>
              </div>
            </div>
          </div>

          <div class="hint-line" id="hintLine">100% local on this computer &middot; Toggle <strong>Expert mode</strong> in the sidebar for advanced controls.</div>
        </div>
      </div>
    </div>

    <!-- Models View (tabbed: Installed / Discover / Network) -->
    <div class="view hidden" id="view-models">
      <div class="page">
        <h2>Models</h2>
        <p class="desc">Live status of local models detected by Felsic on this computer.</p>

        <div class="models-tabs" id="modelsTabs" role="tablist" aria-label="Models sections">
          <button type="button" class="models-tab active" data-mtab="installed" role="tab" aria-selected="true" id="tabInstalledBtn">Installed</button>
          <button type="button" class="models-tab" data-mtab="discover" role="tab" aria-selected="false" id="tabDiscoverBtn">Discover</button>
          <button type="button" class="models-tab expert-only" data-mtab="network" role="tab" aria-selected="false" id="tabNetworkBtn">Network</button>
        </div>

        <div id="mpanel-installed" class="models-panel" role="tabpanel">
          <div class="card-grid" id="modelsGrid"></div>
          <h3 id="profilesHeading" class="hidden" style="margin:26px 0 10px;font-size:15px;font-weight:600">Installed Chat Profiles</h3>
          <div class="card-grid" id="profilesGrid"></div>
        </div>

        <div id="mpanel-discover" class="models-panel hidden" role="tabpanel">
          <div class="catalog-toolbar">
            <input type="search" id="catalogSearch" class="ep-input catalog-search" placeholder="Search models…" aria-label="Search models" />
            <div class="catalog-filters" id="catalogFilters" role="group" aria-label="Filter models">
              <button type="button" class="chip active" data-cflt="all" id="fltAllBtn">All</button>
              <button type="button" class="chip" data-cflt="installed" id="fltInstBtn">Installed</button>
              <button type="button" class="chip" data-cflt="chat" id="fltChatBtn">Chat</button>
              <button type="button" class="chip" data-cflt="image" id="fltImgBtn">Image</button>
      )FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW(        <button type="button" class="chip" data-cflt="video" id="fltVidBtn">Video</button>
              <button type="button" class="chip" data-cflt="omni" id="fltOmniBtn">Voice &amp; Vision</button>
            </div>
          </div>
          <div class="card-grid" id="catalogGrid"></div>
        </div>

        <div id="mpanel-network" class="models-panel hidden expert-only" role="tabpanel">
          <div id="lanEndpointsSection">
            <h3 id="lanEndpointsHeading" style="margin:4px 0 4px;font-size:15px;font-weight:600">Network Endpoints (Workstation / LAN)</h3>
            <p class="desc" id="lanEndpointsSub" style="margin-bottom:12px">Connect a remote Strata or OpenAI-compatible server for Chat and Heavy Model escalation.</p>
            <div class="card ep-form-card">
              <div class="ep-form-grid">
                <div><label for="epId">ID</label><input class="ep-input" id="epId" type="text" placeholder="workstation-qwen4" /></div>
                <div><label for="epName">Name</label><input class="ep-input" id="epName" type="text" placeholder="Workstation Qwen4" /></div>
                <div><label for="epUrl">URL</label><input class="ep-input" id="epUrl" type="text" placeholder="http://192.168.1.42:8080" /></div>
                <div><label for="epModel">Default Model</label><input class="ep-input" id="epModel" type="text" placeholder="qwen4-35b-a3b" /></div>
                <div>
                  <label for="epRole">Role</label>
                  <select class="ep-input" id="epRole">
                    <option value="primary">primary</option>
                    <option value="escalate">escalate</option>
                    <option value="chat">chat</option>
                  </select>
                </div>
                <div><label for="epKey">API Key (optional)</label><input class="ep-input" id="epKey" type="password" placeholder="optional" /></div>
              </div>
              <div class="ep-form-foot">
                <label style="font-size:12px;color:var(--muted);display:flex;align-items:center;gap:6px;margin:0;cursor:pointer">
                  <input type="checkbox" id="epVision" checked /> Vision capable
                </label>
                <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
                  <span id="epFormMsg" style="font-size:11px;color:var(--muted)"></span>
                  <button type="button" class="pill-btn" id="probeAllEpBtn">Probe All</button>
                  <button type="button" class="pill-btn active" id="addEpBtn">Add &amp; Probe</button>
                </div>
              </div>
            </div>
            <div class="card-grid" id="endpointsGrid"></div>
          </div>
        </div>
      </div>
    </div>

    <!-- Monitor View (Expert Mode) -->
    <div class="view hidden" id="view-monitor">
      <div class="page">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;margin-bottom:20px">
          <div>
            <h2 style="margin:0">GPU Monitor</h2>
            <p class="desc" style="margin:4px 0 0">Live VRAM across installed cards. Switch between parallel <strong>cross</strong> mode and dual-GPU <strong>split</strong> mode.</p>
          </div>
          <button class="pill cross" id="monitorModeBtn" style="padding:8px 16px;font-size:13px">Mode: cross</button>
        </div>
        <div class="card-grid" id="gpuGrid"></div>
      </div>
    </div>

    <!-- Tasks View (Expert Mode) -->
    <div class="view hidden" id="view-tasks">
      <div class="page">
        <h2>Tasks</h2>
        <p class="desc">Job history handled by the unified local scheduler.</p>
        <div class="card" style="padding:6px 14px;overflow-x:auto">
          <table>
            <thead><tr><th>ID</th><th>Type</th><th>Model</th><th>GPU</th><th>Status</th><th>Time</th><th>Details</th></tr></thead>
            <tbody id="tasksBody"><tr><td colspan="7" style="color:var(--muted)">No tasks yet.</td></tr></tbody>
          </table>
        </div>
      </div>
    </div>

    <footer class="attr">
      <span><strong>Felsic</strong> v0.1.0 &copy; 2026 cobra91 &middot; AGPL-3.0 + Sec. 7(b)</span>
    </footer>
  </div>
</div>

<div class="auth-overlay hidden" id="authOverlay" role="dialog" aria-modal="true" aria-labelledby="authTitle">
  <div class="auth-card">
    <h3 id="authTitle">Remote Access</h3>
    <p id="authDesc">Enter your Felsic access token to connect.</p>
    <input type="password" id="authTokenInput" autocomplete="off" placeholder="Access token" />
    <div class="auth-err hidden" id="authErr" role="alert"></div>
    <button type="button" class="pill-btn active" id="authSubmitBtn">Connect</button>
  </div>
</div>

<!-- Pretty Floating Screen-Share Overlay Bar (native Tauri always-on-top window OR draggable top-center web bar) -->
<div class="screen-overlay hidden" id="screenOverlayBar" role="region" aria-label="Floating Screen-Share Overlay">
  <div class="so-pill" id="soPill">
    <div class="so-left" id="soDragHandle">
      <span class="so-grip" aria-hidden="true"><svg width="8" height="12" viewBox="0 0 8 12" fill="currentColor"><circle cx="2" cy="2" r="1"/><circle cx="6" cy="2" r="1"/><circle cx="2" cy="6" r="1"/><circle cx="6" cy="6" r="1"/><circle cx="2" cy="10" r="1"/><circle cx="6" cy="10" r="1"/></svg></span>
      <span class="lc-dot" id="ovLiveDot" aria-hidden="true"></span>
      <span class="cv-eq" id="ovEq" aria-hidden="true"><i></i><i></i><i></i><i></i></span>
      <span class="so-state" id="ovStateLabel" aria-live="polite">Sharing screen</span>
    </div>
    <div class="so-actions" id="soActions">
      <button type="button" class="so-icon-btn" id="ovMuteBtn" aria-pressed="false" title="Mute mic" aria-label="Mute mic">
        <svg class="ico-mic" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="2" width="6" height="12" rx="3"></rect><path d="M5 10a7 7 0 0 0 14 0"></path><line x1="12" y1="19" x2="12" y2="22"></line></svg>
        <svg class="ico-mic-off hidden" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="2" y1="2" x2="22" y2="22"></line><path d="M18.89 13.23A7.12 7.12 0 0 0 19 10"></path><path d="M5 10a7 7 0 0 0 12 5"></path><path d="M15 9.34V5a3 3 0 0 0-5.68-1.33"></path><path d="M9 9v3a3 3 0 0 0 5.12 2.12"></path><line x1="12" y1="19" x2="12" y2="22"></line></svg>
      </button>
      <button type="button" class="so-icon-btn" id="ovCamBtn" aria-pressed="false" title="Turn camera on" aria-label="Turn camera on">
        <svg class="ico-cam hidden" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="23 7 16 12 23 17 23 7"></polygon><rect x="1" y="5" width="15" height="14" rx="2" ry="2"></rect></svg>
        <svg class="ico-cam-off" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="2" y1="2" x2="22" y2="22"></line><path d="M16 16v1a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2h2"></path><path d="M10.66 5H14a2 2 0 0 1 2 2v3.34l7-4.34v11l-3.4-2.11"></path></svg>
      </button>
      <button type="button" class="so-icon-btn interrupt idle" id="ovInterruptBtn" title="Interrupt" aria-label="Interrupt">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M18 11V6a2 2 0 0 0-4 0"></path><path d="M14 10V4a2 2 0 0 0-4 0v6"></path><path d="M10 10.5V6a2 2 0 0 0-4 0v8"></path><path d="M18 8a2 2 0 1 1 4 0v6a8 8 0 0 1-8 8h-2a8 8 0 0 1-7-4l-2.5-4.3a2 2 0 0 1 3.4-2L8 15"></path></svg>
      </button>
      <button type="button" class="so-icon-btn" id="ovPreviewBtn" aria-pressed="false" title="Toggle what the model sees" aria-label="Toggle what the model sees">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"></path><circle cx="12" cy="12" r="3"></circle></svg>
      </button>
      <button type="button" class="so-icon-btn hidden" id="ovPopoutBtn" title="Pop out floating bar" aria-label="Pop out floating bar">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"></path><polyline points="15 3 21 3 21 9"></polyline><line x1="10" y1="14" x2="21" y2="3"></line></svg>
      </button>
      <button type="button" class="so-btn" id="ovStopShareBtn" title="Stop sharing">
        <span id="ovStopShareTxt">Stop Share</span>
      </button>
      <button type="button" class="so-icon-btn hidden" id="ovOpenStudioBtn" title="Open Studio" aria-label="Open Studio">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3" width="18" height="18" rx="2"></rect><line x1="9" y1="3" x2="9" y2="21"></line></svg>
      </button>
      <button type="button" class="so-btn stop" id="ovEndBtn" title="End live call">
        <span id="ovEndTxt">End</span>
      </button>
    </div>
    <button type="button" class="so-icon-btn sm" id="ovCollapseBtn" aria-expanded="true" title="Collapse overlay bar" aria-label="Collapse overlay bar">
      <svg class="so-collapse-ico" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="18 15 12 9 6 15"></polyline></svg>
    </button>
  </div>
  <div class="so-caption hidden" id="ovCaption" role="status" aria-live="polite">
    <span class="so-caption-txt" id="ovCaptionTxt"></span>
  </div>
  <div class="so-preview hidden" id="ovPreviewWrap">
    <div class="so-preview-head">
      <span id="ovPreviewTitle">Model sees</span>
      <button type="button" class="cv-icon-btn sm" id="ovPreviewCloseBtn" title="Hide" aria-label="Hide">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>
      </button>
    </div>
    <img id="ovPreviewImg" class="so-preview-img" alt="Live view sent to model" />
  </div>
</div>

<script>
// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

window.FELSIC_LOCALES = window.FELSIC_LOCALES || {};
window.FELSIC_LOCALES.en = {
    new_creation: '+ New creation',
    top_new: 'New creation',
    recent: 'Recent',
    models: 'Models',
    tasks: 'Tasks',
    monitor: 'Monitor',
    expert_mode: 'Expert mode',
    hero_title: 'What do you want to create?',
    hero_image: 'Describe an image in plain words and press Enter.',
    hero_video: 'Describe a short video scene with sound and press Enter.',
    hero_chat: 'Ask a question to your local chat model.',
    ph_image: 'A cozy cabin in snowy mountains at sunset...',
    ph_video: 'A cozy wooden cabin in snowy mountains, smoke rising, gentle wind sound...',
    ph_chat: 'Ask anything...',
    img_chip: 'Image',
    video_chip: 'Video',
    chat_chip: 'Chat',
    sub_image: 'Fast local image generation',
    sub_video: 'Native local video + stereo audio generation',
    sub_chat_ready: 'Ready for c)FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW(onversation',
    sub_chat_off: 'Open Models to enable a chat model',
    st_ready: 'Ready',
    st_on_demand: 'On demand',
    unload_btn: 'Unload',
    reasoning_label: 'Reasoning',
    st_setup: 'Setup needed',
    st_setup_hint: 'Open Models to install or configure',
    setup_image_msg: 'No image model is ready yet. Install one from Models to start creating.',
    setup_video_msg: 'No video model is ready yet. Install one from Models to start creating.',
    setup_chat_msg: 'No chat model is active yet. Open Models to install or activate one.',
    setup_open_models: 'Open Models',
    st_connected: 'Connected',
    st_not_connected: 'Not connected',
    st_coming_soon: 'Coming soon',
    mode_cross: 'Parallel',
    mode_split: 'Combined',
    mode_cross_desc: '2 tasks at once: GPU 0 chats while GPU 1 creates images',
    mode_split_desc: 'Both GPUs combined for 1 large model (more VRAM)',
    role_chat: 'Chat / LLM',
    role_media: 'Image / Video',
    role_shared: 'Combined (VRAM)',
    lang_label: 'Language',
    click_switch: 'Click to switch.',
    hint_line: '100% local on this computer &middot; Toggle <strong>Expert mode</strong> in the sidebar for advanced controls.',
    split_err: 'Combined mode is active. Switch to Parallel mode in Expert mode to generate images.',
    no_creations: 'No creations yet',
    creating_img: 'Creating your image…',
    creating_vid: 'Creating your video + audio…',
    done_in: 'Done in',
    done_lbl: 'Done',
    save_png: 'Save PNG',
    save_mp4: 'Save MP4',
    strata_connect_btn: 'Connect Strata',
    strata_install_btn: 'Install Strata',
    strata_detect_btn: 'Detect',
    strata_desc_connected: 'Connected and ready to chat.',
    strata_desc_binary: 'Strata found on this PC. Load a profile below or click to connect a running server.',
    delete_session: 'Delete creation',
    strata_desc_missing: 'Strata is not installed yet. Install it to enable local chat.',
    strata_connecting: 'Looking for Strata…',
    strata_not_found: 'No running Strata server found.',
    models_sub: 'Live status of local models detected by Felsic on this computer.',
    klein_title: 'Klein 9B (Image)',
    klein_desc_ready: 'Ready to generate images locally.',
    klein_desc_missing: 'Image model not configured yet. Use Models → Discover to download or import it.',
    h3_img_title: 'H3 (Image)',
    h3_img_desc_ready: 'Ready to generate native H3 images locally.',
    h3_img_desc_missing: 'H3 Image model is not installed yet. Download it in Discover below.',
    h3_title: 'H3 (Video + Audio)',
    h3_desc_ready: 'Ready to generate native H3 videos with stereo audio.',
    h3_desc_missing: 'H3 Video model is not installed yet. Download it in Discover below.',
    h3_desc: 'Native H3 video + stereo audio generation.',
    send_title: 'Send',
    preset_fast: 'Square · 512×512',
    preset_sharp: 'Square · 768×768',
    preset_hd: 'Square · 1024×1024',
    preset_land: 'Landscape · 832×512',
    preset_port: 'Portrait · 512×832',
    discover_title: 'Discover',
    tab_installed: 'Installed',
    tab_discover: 'Discover',
    tab_network: 'Network',
    flt_all: 'All',
    flt_installed: 'Installed',
    cat_search_ph: 'Search models…',
    cat_no_match: 'No matching models.',
    fit_vram: '100% VRAM',
    fit_split: 'Combined (2 GPUs)',
    fit_hybrid: 'Hybrid VRAM + RAM',
    fits_yes: 'Fits in VRAM',
    fits_no: 'Too large for current mode',
    fits_yes_simple: 'Works on this PC',
    fits_no_simple: 'Too heavy for this PC',
    kind_image: 'Image creation',
    kind_video: 'Video + audio',
    kind_chat: 'Chat',
    kind_omni: 'Voice & vision',
    tier_compact: 'Compact',
    tier_balanced: 'Balanced',
    cat_installed: 'Installed',
    cat_not_installed: 'Not installed',
    attach_img: 'Attach image',
    attach_img_live: 'Send photo now (or attach if typing)',
    attach_remove: 'Remove image',
    attach_too_large: 'Image too large (max 15 MB).',
    attach_bad_type: 'Unsupported image type (PNG, JPEG, WebP).',
    thinking: 'Thinking…',
    start_err: 'Could not start generation.',
    profiles_title: 'Installed Chat Profiles',
    profile_load_btn: 'Load',
    profile_stop_btn: 'Stop',
    profile_starting: 'Starting…',
    profile_active: 'Active',
    profile_error: 'Could not launch profile.',
    prog_queued: 'Starting…',
    prog_encoding: 'Reading your prompt…',
    prog_step: 'Step',
    prog_decoding_img: 'Finalizing image…',
    prog_decoding_vid: 'Decoding video frames…',
    prog_decoding_aud: 'Generating stereo audio…',
    prog_muxing: 'Saving MP4…',
    cat_download: 'Download',
    cat_downloading: 'Downloading…',
    cat_download_done: 'Downloaded!',
    cat_download_err: 'Download failed',
    cat_dl_err_auth: 'This model requires a Hugging Face access token (HF_TOKEN).',
    cat_dl_err_net: 'Network error. Check your internet connection and retry.',
    cat_dl_err_tool: 'No download tool (curl) found on this computer.',
    cat_dl_err_cancel: 'Download cancelled.',
    cat_import: 'Import…',
    cat_import_prompt: 'Enter full path to local .gguf or .safetensors file:',
    cat_import_done: 'Imported!',
    cat_import_err: 'Import failed',
    auth_title: 'Remote Access',
    auth_desc: 'Enter your Felsic access token to connect.',
    auth_placeholder: 'Access token',
    auth_connect: 'Connect',
    auth_invalid: 'Invalid access token.',
    code_copy: 'Copy',
    code_copied: 'Copied',
    live_btn: 'Live',
    live_start_title: 'Start Live Voice Duplex (Voice only by default; add screen or camera anytime)',
    live_cfg_title: 'Audio, camera and duplex settings',
    pop_title: 'Audio & Camera',
    pop_close: 'Close',
    hero_chat_duplex: 'Speak live in voice-only mode, or share your screen or camera anytime.',
    ph_duplex: 'Type a message or attach a photo while Live is active...',
    sub_duplex_local: 'Live full-duplex (Local Bridge)',
    sub_duplex_ws: 'Live full-duplex (MiniCPM-o 5.5 WS)',
    sub_minicpm_ready: 'Workstation · Chat, Vision & Live Duplex',
    voice_stop: 'End',
    voice_end_call: 'End live call',
    voice_mute: 'Mute mic',
    voice_unmute: 'Unmute mic',
    voice_mic_picker: 'Choose microphone & headset',
    voice_interrupt: 'Interrupt',
    voice_interrupt_title: 'Interrupt model immediately (or just speak)',
    voice_webcam: 'Turn camera on',
    voice_webcam_stop: 'Turn camera off',
    voice_cam_picker: 'Choose camera & default',
    voice_cam_default: 'Default',
    voice_cam_set_default: 'Set as default camera',
    voice_cam_none: 'No camera detected yet',
    voice_screen_share: 'Share screen',
    voice_screen_stop: 'Stop sharing',
    voice_screen_unavail: 'Screen sharing is unavailable in this webview. Open Felsic Studio in Chrome/Edge or the native desktop app.',
    voice_preview: 'Preview',
    voice_cam_hide: 'Hide',
    voice_snap: 'Snap',
    voice_cam_badge: 'CAM',
    voice_cam_live_badge: 'LIVE',
    voice_screen_badge: 'SCREEN',
    voice_screen_cam_badge: 'SCREEN + CAM',
    voice_audio: 'Duplex settings',
    voice_connecting: 'Connecting...',
    voice_listening: 'Listening · Voice',
    voice_listening_cam: 'Listening · Cam',
    voice_listening_screen: 'Sharing screen',
    voice_listening_screen_cam: 'Sharing · Screen + Cam',
    voice_speaking: 'Speaking',
    voice_muted: 'Muted',
    voice_interrupted: 'Interrupted',
    voice_chime_ok: 'Test tone played in headset',
    voice_photo_sent: 'Photo sent to Live',
    voice_cam_preview: 'Camera preview active',
    voice_stop_video_src: 'Stop video source',
    voice_dev_picker: 'Device selector',
    voice_audio_picker_title: 'Microphone & Headset',
    voice_overlay_region: 'Floating Screen-Share Overlay',
    voice_overlay_preview_alt: 'Live view sent to model',
    voice_overlay_open_studio: 'Open Studio',
    voice_overlay_model_sees: 'Model sees',
    voice_overlay_show_preview: 'Toggle what the model sees',
    voice_overlay_popout: 'Pop out floating bar',
    voice_overlay_collapse: 'Collapse overlay bar',
    voice_overlay_expand: 'Expand overlay bar',
    voice_err_screen: 'Screen share error:',
    voice_err_cam: 'Camera error:',
    voice_err_mic_switch: 'Mic switch error:',
    voice_err_mic_unstable: 'Microphone disconnected repeatedly. Automatic switching paused; please select a microphone manually.',
    voice_mic: 'Microphone',
    voice_headset: 'Headset',
    voice_camera: 'Camera',
    voice_test: 'Test',
    voice_engine: 'Duplex Engine',
    voice_engine_local: 'Local Voice Bridge (Whisper + Piper)',
    voice_engine_ws: 'MiniCPM-o 5.5 (Full-Duplex WS)',
    voice_engine_custom: 'Custom WS...',
    voice_advanced: 'Advanced',
    voice_ws_url: 'Duplex WS URL',
    voice_heavy_model: 'Heavy Model Escalation',
    voice_heavy_none: 'None (Fast model only)',
    voice_lang: 'Voice Language',
    voice_sys_mic: 'System Default Mic',
    voice_sys_headset: 'System Default Headset',
    voice_sys_cam: 'System Default Camera',
    voice_not_ready: 'Live voice mode is not ready yet. Enable Expert mode to connect a MiniCPM-o 5.5 server.',
    minicpm_title: 'MiniCPM-o 5.5 (Omni)',
    minicpm_desc: 'Live voice, photo & camera assistant (enable Expert mode to connect a remote server).',
    minicpm_desc_expert: 'Full-duplex voice, photo & webcam via MiniCPM-o 5.5 WS or HTTP endpoint.',
    minicpm_connect_btn: 'Connect MiniCPM-o 5.5',
    minicpm_use_btn: 'Use in Chat',
    minicpm_url_ph: 'ws://host:8080/backend or http://host:19095',
    lan_endpoints_title: 'Network Endpoints (Workstation / LAN)',
    lan_endpoints_sub: 'Connect a remote Strata or OpenAI-compatible server for Chat and Heavy Model escalation.',
    lan_add_btn: 'Add & Probe',
    lan_probe_all: 'Probe All',
    lan_probe: 'Probe',
    lan_set_primary: 'Set Primary',
    lan_delete: 'Delete',
    lan_empty: 'No network endpoints registered yet. Add your Workstation Strata / Qwen4 / NemoChonk URL above.'
};

// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

window.FELSIC_LOCALES = window.FELSIC_LOCALES || {};
window.FELSIC_LOCALES.fr = {
    new_creation: '+ Nouvelle création',
    top_new: 'Nouvelle création',
    recent: 'Récent',
    models: 'Modèles',
    tasks: 'Tâches',
    monitor: 'Moniteur',
    expert_mode: 'Mode expert',
    hero_title: 'Que voulez-vous créer ?',
    hero_image: 'Décrivez une image en mots simples puis appuyez sur Entrée.',
    hero_video: 'Décrivez une courte scène vidéo avec son puis appuyez sur Entrée.',
    hero_chat: 'Posez une question à votre modèle de chat local.',
    ph_image: 'Un chalet chaleureux dans la neige au coucher du soleil...',
    ph_video: 'Un chalet en bois sous la neige, fumée qui monte, bruit de vent doux...',
    ph_chat: 'Demandez ce que vous voulez...',
    img_chip: 'Image',
    video_chip: 'Vidéo',
    chat_chip: 'Chat',
    sub_image: 'Génération d’image locale rapide',
    sub_video: 'Génération vidéo + audio stéréo locale native',
    sub_chat_ready: 'Prêt pour la conversation',
    sub_chat_off: 'Ouvrez Modèles pour activer un modèle de chat',
    st_ready: 'Prêt',
    st_on_demand: 'À la demande',
    unload_btn: 'Décharger',
    reasoning_label: 'Réflexion',
    st_setup: 'Configuration requise',
    st_setup_hint: 'Ouvrir Modèles pour installer ou configurer',
    setup_image_msg: 'Aucun modèle d’image n’est encore prêt. Installez-en un dans Modèles pour commencer.',
    setup_video_msg: 'Aucun modèle vidéo n’est encore prêt. Installez-en un dans Modèles pour commencer.',
    setup_chat_msg: 'Aucun modèle de chat n’est encore actif. Ouvrez Modèles pour en installer ou activer un.',
    setup_open_models: 'Ouvrir Modèles',
    st_connected: 'Connecté',
    st_not_connected: 'Non connecté',
    st_coming_soon: 'Bientôt disponible',
    mode_cross: 'Parallèle',)FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW(
    mode_split: 'Combiné',
    mode_cross_desc: '2 tâches à la fois : GPU 0 discute pendant que GPU 1 crée des images',
    mode_split_desc: 'Les 2 cartes réunies pour 1 gros modèle (plus de VRAM)',
    role_chat: 'Chat / LLM',
    role_media: 'Image / Vidéo',
    role_shared: 'Combiné (VRAM)',
    lang_label: 'Langue',
    click_switch: 'Cliquez pour changer.',
    hint_line: '100 % local sur cet ordinateur &middot; Activez le <strong>Mode expert</strong> dans la barre latérale pour les réglages avancés.',
    split_err: 'Le mode Combiné est actif. Passez en mode Parallèle dans le Mode expert pour générer des images.',
    no_creations: 'Aucune création',
    creating_img: 'Création de votre image…',
    creating_vid: 'Création de votre vidéo + audio…',
    done_in: 'Terminé en',
    done_lbl: 'Terminé',
    save_png: 'Enregistrer PNG',
    save_mp4: 'Enregistrer MP4',
    strata_connect_btn: 'Connecter Strata',
    strata_install_btn: 'Installer Strata',
    strata_detect_btn: 'Détecter',
    strata_desc_connected: 'Connecté et prêt à discuter.',
    strata_desc_binary: 'Strata est présent sur ce PC. Lancez un profil ci-dessous ou cliquez pour détecter un serveur actif.',
    delete_session: 'Supprimer cette création',
    strata_desc_missing: 'Strata n’est pas encore installé. Installez-le pour activer le chat local.',
    strata_connecting: 'Recherche de Strata…',
    strata_not_found: 'Aucun serveur Strata actif trouvé.',
    models_sub: 'État en direct des modèles locaux détectés par Felsic sur cet ordinateur.',
    klein_title: 'Klein 9B (Image)',
    klein_desc_ready: 'Prêt à générer des images localement.',
    klein_desc_missing: 'Modèle image non configuré. Utilisez Modèles → Découvrir pour le télécharger ou l’importer.',
    h3_img_title: 'H3 (Image)',
    h3_img_desc_ready: 'Prêt à générer des images H3 localement.',
    h3_img_desc_missing: 'Modèle H3 Image non installé. Téléchargez-le ci-dessous dans Découvrir.',
    h3_title: 'H3 (Vidéo + Audio)',
    h3_desc_ready: 'Prêt à générer des vidéos H3 natives avec audio stéréo.',
    h3_desc_missing: 'Modèle H3 Vidéo non installé. Téléchargez-le ci-dessous dans Découvrir.',
    h3_desc: 'Génération vidéo + audio stéréo native H3.',
    send_title: 'Envoyer',
    preset_fast: 'Carré · 512×512',
    preset_sharp: 'Carré · 768×768',
    preset_hd: 'Carré · 1024×1024',
    preset_land: 'Paysage · 832×512',
    preset_port: 'Portrait · 512×832',
    discover_title: 'Découvrir',
    tab_installed: 'Installés',
    tab_discover: 'Découvrir',
    tab_network: 'Réseau',
    flt_all: 'Tout',
    flt_installed: 'Installés',
    cat_search_ph: 'Rechercher un modèle…',
    cat_no_match: 'Aucun modèle correspondant.',
    fit_vram: '100 % VRAM',
    fit_split: 'Combiné (2 GPU)',
    fit_hybrid: 'Hybride VRAM + RAM',
    fits_yes: 'Compatible VRAM',
    fits_no: 'Trop grand pour ce mode',
    fits_yes_simple: 'Compatible avec votre PC',
    fits_no_simple: 'Trop lourd pour votre PC',
    kind_image: 'Création d’images',
    kind_video: 'Vidéo + audio',
    kind_chat: 'Chat',
    kind_omni: 'Voix et vision',
    tier_compact: 'Compact',
    tier_balanced: 'Équilibré',
    cat_installed: 'Installé',
    cat_not_installed: 'Non installé',
    attach_img: 'Joindre une image',
    attach_img_live: 'Envoyer une photo en direct (ou joindre au texte)',
    attach_remove: 'Retirer l’image',
    attach_too_large: 'Image trop lourde (max 15 Mo).',
    attach_bad_type: 'Format d’image non supporté (PNG, JPEG, WebP).',
    thinking: 'Réflexion…',
    start_err: 'Impossible de démarrer la génération.',
    profiles_title: 'Profils Chat installés',
    profile_load_btn: 'Charger',
    profile_stop_btn: 'Arrêter',
    profile_starting: 'Démarrage…',
    profile_active: 'Actif',
    profile_error: 'Impossible de lancer ce profil.',
    prog_queued: 'Démarrage…',
    prog_encoding: 'Lecture du prompt…',
    prog_step: 'Étape',
    prog_decoding_img: 'Finalisation de l’image…',
    prog_decoding_vid: 'Décodage des images vidéo…',
    prog_decoding_aud: 'Génération de l’audio stéréo…',
    prog_muxing: 'Enregistrement MP4…',
    cat_download: 'Télécharger',
    cat_downloading: 'Téléchargement…',
    cat_download_done: 'Téléchargé !',
    cat_download_err: 'Échec du téléchargement',
    cat_dl_err_auth: 'Ce modèle nécessite un jeton Hugging Face (HF_TOKEN).',
    cat_dl_err_net: 'Erreur réseau. Vérifiez votre connexion Internet puis réessayez.',
    cat_dl_err_tool: 'Aucun outil de téléchargement (curl) détecté sur cet ordinateur.',
    cat_dl_err_cancel: 'Téléchargement annulé.',
    cat_import: 'Importer…',
    cat_import_prompt: 'Chemin complet du fichier local .gguf ou .safetensors :',
    cat_import_done: 'Importé !',
    cat_import_err: 'Échec de l’import',
    auth_title: 'Accès à distance',
    auth_desc: 'Saisissez votre jeton d’accès Felsic pour vous connecter.',
    auth_placeholder: 'Jeton d’accès',
    auth_connect: 'Connexion',
    auth_invalid: 'Jeton d’accès invalide.',
    code_copy: 'Copier',
    code_copied: 'Copié',
    live_btn: 'Live',
    live_start_title: 'Démarrer le Duplex vocal (Voix seule par défaut ; écran ou caméra en 1 clic)',
    live_cfg_title: 'Réglages audio, caméra et duplex',
    pop_title: 'Audio & Caméra',
    pop_close: 'Fermer',
    hero_chat_duplex: 'Parlez en direct (voix seule par défaut), ou partagez votre écran ou caméra à tout moment.',
    ph_duplex: 'Écrivez un message ou joignez une photo pendant le Live...',
    sub_duplex_local: 'Full-duplex en direct (Pont local)',
    sub_duplex_ws: 'Full-duplex en direct (MiniCPM-o 5.5 WS)',
    sub_minicpm_ready: 'Workstation · Chat, Vision et Live Duplex',
    voice_stop: 'Quitter',
    voice_end_call: 'Terminer l’appel live',
    voice_mute: 'Couper le micro',
    voice_unmute: 'Réactiver le micro',
    voice_mic_picker: 'Choisir micro et casque',
    voice_interrupt: 'Interrompre',
    voice_interrupt_title: 'Interrompre le modèle instantanément (ou parlez directement)',
    voice_webcam: 'Activer la caméra',
    voice_webcam_stop: 'Couper la caméra',
    voice_cam_picker: 'Choisir la caméra et celle par défaut',
    voice_cam_default: 'Par défaut',
    voice_cam_set_default: 'Définir comme caméra par défaut',
    voice_cam_none: 'Aucune caméra détectée',
    voice_screen_share: 'Partager l’écran',
    voice_screen_stop: 'Arrêter le partage',
    voice_screen_unavail: 'Le partage d’écran n’est pas disponible dans cette vue web. Utilisez Chrome/Edge ou l’application desktop.',
    voice_preview: 'Aperçu',
    voice_cam_hide: 'Masquer',
    voice_snap: 'Capturer',
    voice_cam_badge: 'CAM',
    voice_cam_live_badge: 'LIVE',
    voice_screen_badge: 'ÉCRAN',
    voice_screen_cam_badge: 'ÉCRAN + CAM',
    voice_audio: 'Réglages duplex',
    voice_connecting: 'Connexion...',
    voice_listening: 'À l’écoute · Voix',
    voice_listening_cam: 'À l’écoute · Caméra',
    voice_listening_screen: 'Partage d’écran',
    voice_listening_screen_cam: 'Partage · Écran + Cam',
    voice_speaking: 'Réponse...',
    voice_muted: 'Micro coupé',
    voice_interrupted: 'Interrompu',
    voice_chime_ok: 'Son de test joué dans le casque',
    voice_photo_sent: 'Photo envoyée au Live',
    voice_cam_preview: 'Aperçu caméra actif',
    voice_stop_video_src: 'Arrêter la source vidéo',
    voice_dev_picker: 'Sélecteur de périphérique',
    voice_audio_picker_title: 'Micro et casque',
    voice_overlay_region: 'Bandeau flottant de partage d’écran',
    voice_overlay_preview_alt: 'Vue en direct envoyée au modèle',
    voice_overlay_open_studio: 'Ouvrir Studio',
    voice_overlay_model_sees: 'Vue du modèle',
    voice_overlay_show_preview: 'Afficher ce que voit le modèle',
    voice_overlay_popout: 'Détacher le bandeau flottant',
    voice_overlay_collapse: 'Réduire le bandeau',
    voice_overlay_expand: 'Déplier le bandeau',
    voice_err_screen: 'Erreur partage d’écran :',
    voice_err_cam: 'Erreur caméra :',
    voice_err_mic_switch: 'Erreur changement micro :',
    voice_err_mic_unstable: 'Le micro s’est déconnecté à plusieurs reprises. Bascule automatique en pause ; choisissez un micro manuellement.',
    voice_mic: 'Microphone',
    voice_headset: 'Casque',
    voice_camera: 'Caméra',
    voice_test: 'Tester',
    voice_engine: 'Moteur duplex',
    voice_engine_local: 'Pont vocal local (Whisper + Piper)',
    voice_engine_ws: 'MiniCPM-o 5.5 (Full-Duplex WS)',
    voice_engine_custom: 'WS personnalisé...',
    voice_advanced: 'Avancé',
    voice_ws_url: 'URL WS Duplex',
    voice_heavy_model: 'Escalade modèle lourd',
    voice_heavy_none: 'Aucun (modèle rapide seul)',
    voice_lang: 'Langue vocale',
    voice_sys_mic: 'Micro par défaut',
    voice_sys_headset: 'Casque par défaut',
    voice_sys_cam: 'Caméra par défaut',
    voice_not_ready: 'Le mode vocal Live n’est pas encore prêt. Activez le Mode expert pour connecter un serveur MiniCPM-o 5.5.',
    minicpm_title: 'MiniCPM-o 5.5 (Omni)',
    minicpm_desc: 'Assistant voix, photo et caméra en direct (activez le Mode expert pour connecter un serveur distant).',
    minicpm_desc_expert: 'Voix, photo et webcam full-duplex via WS MiniCPM-o 5.5 ou endpoint HTTP.',
    minicpm_connect_btn: 'Connecter MiniCPM-o 5.5',
    minicpm_use_btn: 'Utiliser dans le Chat',
    minicpm_url_ph: 'ws://host:8080/backend ou http://host:19095',
    lan_endpoints_title: 'Endpoints réseau (Workstation / LAN)',
    lan_endpoints_sub: 'Connectez un serveur Strata ou OpenAI distant pour le Chat et l’escalade vers un gros modèle.',
    lan_add_btn: 'Ajouter & Tester',
    lan_probe_all: 'Tout tester',
    lan_probe: 'Tester',
    lan_set_primary: 'Définir principal',
    lan_delete: 'Supprimer',
    lan_empty: 'Aucun endpoint réseau enregistré. Ajoutez l’URL Strata / Qwen4 / NemoChonk de votre Workstation ci-dessus.'
};

// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

window.FELSIC_LOCALES = window.FELSIC_LOCALES || {};
window.FELSIC_LOCALES.es = {
    new_creation: '+ Nueva creación',
    top_new: 'Nueva creación',
    recent: 'Reciente',
    models: 'Modelos',
    tasks: 'Tareas',
    monitor: 'Monitor',
    expert_mode: 'Modo experto',
    hero_title: '¿Qué quieres crear?',
    hero_image: 'Describe una imagen con palabras sencillas y pulsa Enter.',
    hero_video: 'Describe una escena corta de vídeo con sonido y pulsa Enter.',
    hero_chat: 'Haz una pregunta a tu modelo de chat local.',
    ph_image: 'Una cabaña acogedora en la nieve al atardecer...',
    ph_video: 'Una cabaña de madera nevada, humo saliendo, suave viento...',
    ph_chat: 'Pregunta lo que quieras...',
    img_chip: 'Imagen',
    video_chip: 'Vídeo',
    chat_chip: 'Chat',
    sub_image: 'Generación local rápida de imágenes',
    sub_video: 'Generación nativa de vídeo + audio estéreo local',
    sub_chat_ready: 'Listo para conversar',
    sub_chat_off: 'Abre Modelos para activar un modelo de chat',
    st_ready: 'Listo',
    st_on_demand: 'Bajo demanda',
    unload_btn: 'Descargar',
    reasoning_label: 'Razonamiento',
    st_setup: 'Configuración necesaria',
    st_setup_hint: 'Abrir Modelos para instalar o configurar',
    setup_image_msg: 'Aún no hay ningún modelo de imagen listo. Instala uno en Modelos para empezar.',
    setup_video_msg: 'Aún no hay ningún modelo de vídeo listo. Instala uno en Modelos para empezar.',
    setup_chat_msg: 'Aún no hay ningún modelo de chat activo. Abre Modelos para instalar o activar uno.',
    setup_open_models: 'Abrir Modelos',
    st_connected: 'Conectado',
    st_not_connected: 'No conectado',
    st_coming_soon: 'P)FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW(róximamente',
    mode_cross: 'Paralelo',
    mode_split: 'Combinado',
    mode_cross_desc: '2 tareas a la vez: GPU 0 chatea mientras GPU 1 crea imágenes',
    mode_split_desc: 'Ambas GPUs juntas para 1 modelo grande (más VRAM)',
    role_chat: 'Chat / LLM',
    role_media: 'Imagen / Vídeo',
    role_shared: 'Combinado (VRAM)',
    lang_label: 'Idioma',
    click_switch: 'Haz clic para cambiar.',
    hint_line: '100 % local en este equipo &middot; Activa el <strong>Modo experto</strong> en la barra lateral para los ajustes avanzados.',
    split_err: 'El modo Combinado está activo. Cambia al modo Paralelo en el Modo experto para generar imágenes.',
    no_creations: 'Aún no hay creaciones',
    creating_img: 'Creando tu imagen…',
    creating_vid: 'Creando tu vídeo + audio…',
    done_in: 'Listo en',
    done_lbl: 'Listo',
    save_png: 'Guardar PNG',
    save_mp4: 'Guardar MP4',
    strata_connect_btn: 'Conectar Strata',
    strata_install_btn: 'Instalar Strata',
    strata_detect_btn: 'Detectar',
    strata_desc_connected: 'Conectado y listo para chatear.',
    strata_desc_binary: 'Strata está en este PC. Inicia un perfil abajo o haz clic para conectar un servidor activo.',
    delete_session: 'Eliminar esta creación',
    strata_desc_missing: 'Strata aún no está instalado. Instálalo para activar el chat local.',
    strata_connecting: 'Buscando Strata…',
    strata_not_found: 'No se encontró un servidor Strata activo.',
    models_sub: 'Estado en directo de los modelos locales detectados por Felsic en este equipo.',
    klein_title: 'Klein 9B (Imagen)',
    klein_desc_ready: 'Listo para generar imágenes localmente.',
    klein_desc_missing: 'Modelo de imagen sin configurar. Usa Modelos → Descubrir para descargarlo o importarlo.',
    h3_img_title: 'H3 (Imagen)',
    h3_img_desc_ready: 'Listo para generar imágenes H3 localmente.',
    h3_img_desc_missing: 'Modelo H3 Imagen no instalado. Descárgalo abajo en Descubrir.',
    h3_title: 'H3 (Vídeo + Audio)',
    h3_desc_ready: 'Listo para generar vídeos H3 nativos con audio estéreo.',
    h3_desc_missing: 'Modelo H3 Vídeo no instalado. Descárgalo abajo en Descubrir.',
    h3_desc: 'Generación nativa de vídeo + audio estéreo H3.',
    send_title: 'Enviar',
    preset_fast: 'Cuadrado · 512×512',
    preset_sharp: 'Cuadrado · 768×768',
    preset_hd: 'Cuadrado · 1024×1024',
    preset_land: 'Horizontal · 832×512',
    preset_port: 'Vertical · 512×832',
    discover_title: 'Descubrir',
    tab_installed: 'Instalados',
    tab_discover: 'Descubrir',
    tab_network: 'Red',
    flt_all: 'Todo',
    flt_installed: 'Instalados',
    cat_search_ph: 'Buscar modelos…',
    cat_no_match: 'No hay modelos que coincidan.',
    fit_vram: '100 % VRAM',
    fit_split: 'Combinado (2 GPU)',
    fit_hybrid: 'Híbrido VRAM + RAM',
    fits_yes: 'Cabe en VRAM',
    fits_no: 'Demasiado grande para este modo',
    fits_yes_simple: 'Compatible con este PC',
    fits_no_simple: 'Demasiado pesado para este PC',
    kind_image: 'Creación de imágenes',
    kind_video: 'Vídeo + audio',
    kind_chat: 'Chat',
    kind_omni: 'Voz y visión',
    tier_compact: 'Compacto',
    tier_balanced: 'Equilibrado',
    cat_installed: 'Instalado',
    cat_not_installed: 'No instalado',
    attach_img: 'Adjuntar imagen',
    attach_img_live: 'Enviar foto en directo (o adjuntar al texto)',
    attach_remove: 'Quitar imagen',
    attach_too_large: 'Imagen demasiado grande (máx. 15 MB).',
    attach_bad_type: 'Formato no soportado (PNG, JPEG, WebP).',
    thinking: 'Pensando…',
    start_err: 'No se pudo iniciar la generación.',
    profiles_title: 'Perfiles de Chat instalados',
    profile_load_btn: 'Cargar',
    profile_stop_btn: 'Detener',
    profile_starting: 'Iniciando…',
    profile_active: 'Activo',
    profile_error: 'No se pudo iniciar el perfil.',
    prog_queued: 'Iniciando…',
    prog_encoding: 'Leyendo tu prompt…',
    prog_step: 'Paso',
    prog_decoding_img: 'Finalizando la imagen…',
    prog_decoding_vid: 'Decodificando fotogramas…',
    prog_decoding_aud: 'Generando audio estéreo…',
    prog_muxing: 'Guardando MP4…',
    cat_download: 'Descargar',
    cat_downloading: 'Descargando…',
    cat_download_done: '¡Descargado!',
    cat_download_err: 'Error de descarga',
    cat_dl_err_auth: 'Este modelo requiere un token de Hugging Face (HF_TOKEN).',
    cat_dl_err_net: 'Error de red. Comprueba tu conexión a Internet y reintenta.',
    cat_dl_err_tool: 'No se encontró ninguna herramienta de descarga (curl) en este equipo.',
    cat_dl_err_cancel: 'Descarga cancelada.',
    cat_import: 'Importar…',
    cat_import_prompt: 'Ruta completa del archivo local .gguf o .safetensors:',
    cat_import_done: '¡Importado!',
    cat_import_err: 'Error de importación',
    auth_title: 'Acceso remoto',
    auth_desc: 'Introduce tu token de acceso de Felsic para conectar.',
    auth_placeholder: 'Token de acceso',
    auth_connect: 'Conectar',
    auth_invalid: 'Token de acceso no válido.',
    code_copy: 'Copiar',
    code_copied: 'Copiado',
    live_btn: 'Live',
    live_start_title: 'Iniciar Dúplex por voz (solo voz por defecto; añade pantalla o cámara en 1 clic)',
    live_cfg_title: 'Ajustes de audio, cámara y dúplex',
    pop_title: 'Audio y cámara',
    pop_close: 'Cerrar',
    hero_chat_duplex: 'Habla en directo (solo voz por defecto) o comparte tu pantalla o cámara cuando quieras.',
    ph_duplex: 'Escribe un mensaje o adjunta una foto durante Live...',
    sub_duplex_local: 'Full-duplex en directo (Puente local)',
    sub_duplex_ws: 'Full-duplex en directo (MiniCPM-o 5.5 WS)',
    sub_minicpm_ready: 'Workstation · Chat, Visión y Live Dúplex',
    voice_stop: 'Salir',
    voice_end_call: 'Finalizar llamada en vivo',
    voice_mute: 'Silenciar micro',
    voice_unmute: 'Activar micro',
    voice_mic_picker: 'Elegir micrófono y auriculares',
    voice_interrupt: 'Interrumpir',
    voice_interrupt_title: 'Interrumpir al modelo al instante (o solo habla)',
    voice_webcam: 'Activar cámara',
    voice_webcam_stop: 'Apagar cámara',
    voice_cam_picker: 'Elegir cámara y predeterminada',
    voice_cam_default: 'Predeterminada',
    voice_cam_set_default: 'Establecer como cámara predeterminada',
    voice_cam_none: 'No se detectó ninguna cámara',
    voice_screen_share: 'Compartir pantalla',
    voice_screen_stop: 'Dejar de compartir',
    voice_screen_unavail: 'Compartir pantalla no está disponible en esta vista web. Abre Chrome/Edge o la app de escritorio.',
    voice_preview: 'Vista previa',
    voice_cam_hide: 'Ocultar',
    voice_snap: 'Foto',
    voice_cam_badge: 'CAM',
    voice_cam_live_badge: 'LIVE',
    voice_screen_badge: 'PANTALLA',
    voice_screen_cam_badge: 'PANTALLA + CAM',
    voice_audio: 'Ajustes de dúplex',
    voice_connecting: 'Conectando...',
    voice_listening: 'Escuchando · Voz',
    voice_listening_cam: 'Escuchando · Cámara',
    voice_listening_screen: 'Compartiendo pantalla',
    voice_listening_screen_cam: 'Compartiendo · Pantalla + Cámara',
    voice_speaking: 'Hablando...',
    voice_muted: 'Silenciado',
    voice_interrupted: 'Interrumpido',
    voice_chime_ok: 'Tono de prueba reproducido',
    voice_photo_sent: 'Foto enviada al Live',
    voice_cam_preview: 'Vista previa de cámara activa',
    voice_stop_video_src: 'Detener fuente de vídeo',
    voice_dev_picker: 'Selector de dispositivo',
    voice_audio_picker_title: 'Micrófono y auriculares',
    voice_overlay_region: 'Barra flotante de pantalla compartida',
    voice_overlay_preview_alt: 'Vista en directo enviada al modelo',
    voice_overlay_open_studio: 'Abrir Studio',
    voice_overlay_model_sees: 'Vista del modelo',
    voice_overlay_show_preview: 'Mostrar lo que ve el modelo',
    voice_overlay_popout: 'Separar barra flotante',
    voice_overlay_collapse: 'Contraer barra',
    voice_overlay_expand: 'Expandir barra',
    voice_err_screen: 'Error al compartir pantalla:',
    voice_err_cam: 'Error de cámara:',
    voice_err_mic_switch: 'Error al cambiar micrófono:',
    voice_err_mic_unstable: 'El micrófono se desconectó varias veces. Cambio automático en pausa; selecciona un micrófono manualmente.',
    voice_mic: 'Micrófono',
    voice_headset: 'Auriculares',
    voice_camera: 'Cámara',
    voice_test: 'Probar',
    voice_engine: 'Motor dúplex',
    voice_engine_local: 'Puente vocal local (Whisper + Piper)',
    voice_engine_ws: 'MiniCPM-o 5.5 (Full-Duplex WS)',
    voice_engine_custom: 'WS personalizado...',
    voice_advanced: 'Avanzado',
    voice_ws_url: 'URL WS Dúplex',
    voice_heavy_model: 'Escalado a modelo pesado',
    voice_heavy_none: 'Ninguno (solo modelo rápido)',
    voice_lang: 'Idioma de voz',
    voice_sys_mic: 'Micrófono predeterminado',
    voice_sys_headset: 'Auriculares predeterminados',
    voice_sys_cam: 'Cámara predeterminada',
    voice_not_ready: 'El modo de voz Live aún no está listo. Activa el Modo experto para conectar un servidor MiniCPM-o 5.5.',
    minicpm_title: 'MiniCPM-o 5.5 (Omni)',
    minicpm_desc: 'Asistente de voz, foto y cámara en directo (activa el Modo experto para conectar un servidor remoto).',
    minicpm_desc_expert: 'Voz, foto y webcam full-duplex por WS MiniCPM-o 5.5 o endpoint HTTP.',
    minicpm_connect_btn: 'Conectar MiniCPM-o 5.5',
    minicpm_use_btn: 'Usar en el Chat',
    minicpm_url_ph: 'ws://host:8080/backend o http://host:19095',
    lan_endpoints_title: 'Endpoints de red (Workstation / LAN)',
    lan_endpoints_sub: 'Conecta un servidor Strata o OpenAI remoto para Chat y escalado a modelos grandes.',
    lan_add_btn: 'Añadir y probar',
    lan_probe_all: 'Probar todos',
    lan_probe: 'Probar',
    lan_set_primary: 'Marcar principal',
    lan_delete: 'Eliminar',
    lan_empty: 'No hay endpoints de red registrados. Añade arriba la URL Strata / Qwen4 / NemoChonk de tu Workstation.'
};

// Copyright (c) 2026 cobra91.
// SPDX-License-Identifier: AGPL-3.0-only WITH Kernel-Linking-Exception
// See LICENSE and NOTICE in the repository root.

const _isTauriOrigin =
  location.hostname === 'tauri.localhost' ||
  location.hostname.endsWith('.tauri.localhost') ||
  location.protocol === 'tauri:' ||
  location.protocol === 'asset:';
const API_BASE = (!_isTauriOrigin && (location.protocol === 'http:' || location.protocol === 'https:'))
  ? ''
  : 'http://127.0.0.1:8090';
const STORE_KEY = 'felsic_studio_sessions_v1';
const EXPERT_KEY = 'felsic_studio_expert_v1';
const TOKEN_KEY = 'felsic_studio_api_token_v1';
const CV_STORAGE_KEY = 'felsic_studio_voice_prefs_v1';
const MINICPM_WS_KEY = 'felsic_studio_minicpm_ws_v1';
let apiToken = '';
try { apiToken = localStorage.getItem(TOKEN_KEY) || ''; } catch (e) {}

let FELSIC_TOKEN = (document.querySelector('meta[name="felsic-token"]') || {}).content || '';
const _nativeFetch = window.fetch.bind(window);
let _tokenBootstrapPromise = null;
async function ensureFelsicToken(forceRefresh = false) {
  if (FELSIC_TOKEN && !forceRefresh) return FELSIC_TOKEN;
  if (!_tokenBootstrapPromise) {
    _tokenBootstrapPromise = _nativeFetch((API_BASE || '') + '/')
      .then(r => r.ok ? r.text() : '')
      .then(html => {
        const m = html.match(/<meta\s+name="felsic-token"\s+content="([^"]+)"/i);
        if (m && m[1]) FELSIC_TOKEN = m[1];
        return FELSIC_TOKEN;
      })
      .catch(() => '')
      .finally(() => { _tokenBootstrapPromise = null; });
  }
  return _tokenBootstrapPromise;
}

function showAuthOverlay(errMsg) {
  const ov = document.getElementById('authOverlay');
  if (!ov) return;
  if (!ov.classList.contains('hidden') && !errMsg) return;
  const errEl = document.getElementById('authErr');
  if (errEl) {
    if (errMsg) { errEl.textContent = errMsg; errEl.classList.remove('hidden'); }
    else { errEl.classList.add('hidden'); }
  }
  ov.classList.remove('hidden');
  const inp = document.getElementById('authTokenInput');
  if (inp) inp.focus();
}

window.fetch = as)FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW(ync (input, init) => {
  const url = typeof input === 'string' ? input : (input && input.url ? input.url : '');
  const method = ((init && init.method) || 'GET').toUpperCase();
  const isApi = url.startsWith('/v1/') || (API_BASE && url.startsWith(API_BASE + '/v1/'));
  const needsCsrf = isApi && !apiToken && method !== 'GET';
  if (needsCsrf && !FELSIC_TOKEN) {
    await ensureFelsicToken();
  }
  const buildOpts = () => {
    const opts = init ? Object.assign({}, init) : {};
    if (isApi && (apiToken || FELSIC_TOKEN)) {
      const hdrs = new Headers(opts.headers || {});
      if (apiToken && !hdrs.has('Authorization')) hdrs.set('Authorization', 'Bearer ' + apiToken);
      if (FELSIC_TOKEN && !hdrs.has('X-Felsic-Token')) hdrs.set('X-Felsic-Token', FELSIC_TOKEN);
      opts.headers = hdrs;
    }
    return opts;
  };
  let resp = await _nativeFetch(input, buildOpts());
  if (isApi && resp.status === 401) {
    let isCsrfMissing = false;
    try {
      const cloneTxt = await resp.clone().text();
      isCsrfMissing = cloneTxt.includes('unauthorized_missing_felsic_token');
    } catch (e) {}
    if (isCsrfMissing) {
      await ensureFelsicToken(true);
      if (FELSIC_TOKEN) {
        resp = await _nativeFetch(input, buildOpts());
      }
    }
    if (resp.status === 401) {
      let stillCsrfOnly = false;
      try {
        const txt2 = await resp.clone().text();
        stillCsrfOnly = txt2.includes('unauthorized_missing_felsic_token');
      } catch (e) {}
      if (!stillCsrfOnly) {
        showAuthOverlay(apiToken ? i18n('auth_invalid') : '');
      }
    }
  }
  return resp;
};

function applyMediaSrc(el, fullUrl) {
  if (!el || !fullUrl) return;
  if (!apiToken) {
    el.src = fullUrl;
    return;
  }
  const baseUrl = fullUrl.split('?')[0];
  fetch(baseUrl).then(r => {
    if (!r.ok) return null;
    return r.blob();
  }).then(blob => {
    if (!blob || !el.isConnected) return;
    el.src = URL.createObjectURL(blob);
  }).catch(() => {});
}

const MAX_RAW_ATTACH_BYTES = 15 * 1024 * 1024;
const DOWNSCALE_THRESHOLD_BYTES = 1 * 1024 * 1024;
const ALLOWED_IMG_TYPES = new Set(['image/png', 'image/jpeg', 'image/webp']);
let pendingImage = null; // { name, type, dataUrl }

function readAndNormalizeImageFile(file, onReady, onError) {
  if (!file) return;
  if (!ALLOWED_IMG_TYPES.has(file.type)) {
    if (onError) onError(i18n('attach_bad_type'));
    return;
  }
  if (file.size > MAX_RAW_ATTACH_BYTES) {
    if (onError) onError(i18n('attach_too_large'));
    return;
  }
  if (file.size <= DOWNSCALE_THRESHOLD_BYTES) {
    const reader = new FileReader();
    reader.onload = () => {
      const result = typeof reader.result === 'string' ? reader.result : '';
      if (result.startsWith('data:image/')) onReady({ name: file.name, type: file.type, dataUrl: result });
    };
    reader.readAsDataURL(file);
    return;
  }
  const objUrl = URL.createObjectURL(file);
  const img = new Image();
  img.onload = () => {
    try {
      const maxDim = 1280;
      let w = img.naturalWidth || 1280;
      let h = img.naturalHeight || 720;
      if (w > maxDim || h > maxDim) {
        const sc = maxDim / Math.max(w, h);
        w = Math.max(1, Math.round(w * sc));
        h = Math.max(1, Math.round(h * sc));
      }
      const c = document.createElement('canvas');
      c.width = w;
      c.height = h;
      c.getContext('2d').drawImage(img, 0, 0, w, h);
      const dataUrl = c.toDataURL('image/jpeg', 0.82);
      onReady({ name: file.name, type: 'image/jpeg', dataUrl });
    } catch (e) {
      if (onError) onError(i18n('attach_bad_type'));
    } finally {
      URL.revokeObjectURL(objUrl);
    }
  };
  img.onerror = () => {
    URL.revokeObjectURL(objUrl);
    if (onError) onError(i18n('attach_bad_type'));
  };
  img.src = objUrl;
}

function renderAttachPreview() {
  const box = document.getElementById('attachPreview');
  if (!box) return;
  box.innerHTML = '';
  if (!pendingImage) {
    box.classList.add('hidden');
    return;
  }
  box.classList.remove('hidden');
  const img = document.createElement('img');
  img.className = 'attach-thumb';
  img.alt = pendingImage.name;
  img.src = pendingImage.dataUrl;
  const name = document.createElement('span');
  name.className = 'attach-name';
  name.textContent = pendingImage.name;
  const rm = document.createElement('button');
  rm.type = 'button';
  rm.className = 'attach-remove';
  rm.textContent = '\u00d7';
  rm.setAttribute('aria-label', i18n('attach_remove'));
  rm.title = i18n('attach_remove');
  rm.addEventListener('click', clearPendingImage);
  box.appendChild(img);
  box.appendChild(name);
  box.appendChild(rm);
}

function clearPendingImage() {
  pendingImage = null;
  const input = document.getElementById('imgFileInput');
  if (input) input.value = '';
  renderAttachPreview();
}

function handleAttachFile(file) {
  if (!file) return;
  readAndNormalizeImageFile(
    file,
    (imgObj) => {
      const promptEl = document.getElementById('promptInput');
      const hasTypedText = !!(promptEl && promptEl.value.trim());
      if (chatVoice.active && chatVoice.ready && chatVoice.ws && chatVoice.ws.readyState === WebSocket.OPEN && !hasTypedText) {
        const input = document.getElementById('imgFileInput');
        if (input) input.value = '';
        sendLiveDuplexTextAndPhoto('', imgObj.dataUrl);
      } else {
        pendingImage = imgObj;
        renderAttachPreview();
      }
    },
    (errMsg) => {
      clearPendingImage();
      const box = document.getElementById('attachPreview');
      if (box) {
        box.classList.remove('hidden');
        box.textContent = errMsg;
      }
    }
  );
}

const LANG_KEY = 'felsic_studio_lang_v1';
const CHAT_MODEL_KEY = 'felsic_studio_chat_model_v1';
const IMG_MODEL_KEY = 'felsic_studio_img_model_v1';
const MINICPM_CHAT_MODEL_ID = '__minicpm_ws__';
let strataModels = [];
let studioDuplexWsUrl = '';
let studioDuplexConfigured = false;
let duplexEngineExplicitCustom = false;
let miniCpmWsStatus = 'unknown'; // 'unknown' | 'online' | 'offline'
let activeMiniCpmTurnAbort = null;
let activeMiniCpmTurnGen = 0;
let savedChatModelPref = '';
let selectedChatModel = '';
let selectedImageModel = 'klein-9b';
try {
  savedChatModelPref = localStorage.getItem(CHAT_MODEL_KEY) || '';
  selectedChatModel = savedChatModelPref;
} catch (e) {}
try {
  const savedImg = localStorage.getItem(IMG_MODEL_KEY);
  if (savedImg === 'klein-9b' || savedImg === 'h3-image') selectedImageModel = savedImg;
} catch (e) {}

function getDefaultProxyWsUrl() {
  if (!_isTauriOrigin && typeof window !== 'undefined' && window.location &&
      (window.location.protocol === 'https:' || window.location.protocol === 'http:')) {
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    return proto + '//' + window.location.host + '/backend';
  }
  return 'ws://127.0.0.1:8090/backend';
}

function isDefaultLocalWsUrl(u) {
  const s = (u || '').trim();
  return !s || s === 'ws://127.0.0.1:8080/backend' || s === 'ws://localhost:8080/backend' ||
         s === 'ws://127.0.0.1:8090/backend' || s === 'ws://localhost:8090/backend' ||
         s === getDefaultProxyWsUrl();
}

function resolveConnectWsUrl(rawUrl) {
  let u = (rawUrl || '').trim();
  const proxyUrl = getDefaultProxyWsUrl();
  if (isDefaultLocalWsUrl(u)) {
    u = proxyUrl;
  }
  if (u === proxyUrl && apiToken && !u.includes('token=')) {
    u += (u.includes('?') ? '&' : '?') + 'token=' + encodeURIComponent(apiToken);
  }
  return u;
}

function isNonLoopbackWsUrl(u) {
  return typeof u === 'string' &&
    (u.startsWith('ws://') || u.startsWith('wss://')) &&
    !isDefaultLocalWsUrl(u);
}

function getMiniCpmWsUrl() {
  let saved = '';
  try { saved = (localStorage.getItem(MINICPM_WS_KEY) || '').trim(); } catch (e) {}
  if (duplexEngineExplicitCustom) {
    return isNonLoopbackWsUrl(saved) ? saved : '';
  }
  const u = (studioDuplexWsUrl || '').trim();
  if (isNonLoopbackWsUrl(u)) return u;
  return isNonLoopbackWsUrl(saved) ? saved : '';
}

function minicpmHostLabel(wsUrl) {
  try {
    const h = new URL(wsUrl).hostname;
    return h ? ('MiniCPM-o 5.5 · ' + h) : 'MiniCPM-o 5.5';
  } catch (e) {
    return 'MiniCPM-o 5.5';
  }
}

function localSelectedChatModel() {
  return (selectedChatModel && selectedChatModel !== MINICPM_CHAT_MODEL_ID) ? selectedChatModel : '';
}

function isMiniCpmSelected() {
  return selectedChatModel === MINICPM_CHAT_MODEL_ID && !!getMiniCpmWsUrl();
}

function abortActiveMiniCpmTurn(reason = '') {
  activeMiniCpmTurnGen++;
  if (typeof activeMiniCpmTurnAbort === 'function') {
    const fn = activeMiniCpmTurnAbort;
    activeMiniCpmTurnAbort = null;
    fn(reason);
  }
}

const I18N = window.FELSIC_LOCALES || {};

let currentLang = 'en';
function i18n(key) {
  return (I18N[currentLang] && I18N[currentLang][key]) || (I18N.en && I18N.en[key]) || key;
}

function gpuModeLabel(mode) {
  const expert = document.body.classList.contains('expert');
  let label;
  if (mode === 'cross') label = i18n('mode_cross');
  else if (mode === 'split') label = i18n('mode_split');
  else label = mode ? String(mode) : 'Unknown';
  return expert ? `${label} (${mode || 'unknown'})` : label;
}

function updateGpuModeButtons() {
  const isDualGpu = gpuCount >= 2;
  const label = gpuModeLabel(gpuMode);
  const title = (gpuMode === 'cross' ? i18n('mode_cross_desc') : i18n('mode_split_desc')) + ' ' + i18n('click_switch');
  const pill = document.getElementById('gpuModePill');
  if (pill) {
    pill.textContent = label;
    pill.title = title;
    pill.className = 'pill ' + gpuMode + ' expert-only' + (isDualGpu ? '' : ' hidden');
  }
  const mBtn = document.getElementById('monitorModeBtn');
  if (mBtn) {
    mBtn.textContent = label;
    mBtn.title = title;
    mBtn.className = 'pill ' + gpuMode + (isDualGpu ? '' : ' hidden');
  }
}

function setTxt(id, key) {
  const el = document.getElementById(id);
  if (el) el.textContent = i18n(key);
}

function applyLanguage(lang) {
  currentLang = I18N[lang] ? lang : 'en';
  try { localStorage.setItem(LANG_KEY, currentLang); } catch (e) {}
  document.documentElement.lang = currentLang;
  const sel = document.getElementById('langSelect');
  if (sel) {
    sel.value = currentLang;
    sel.setAttribute('aria-label', i18n('lang_label'));
  }
  const langSeg = document.getElementById('langSeg');
  if (langSeg) {
    langSeg.setAttribute('aria-label', i18n('lang_label'));
    langSeg.querySelectorAll('.lang-seg-btn').forEach(btn => {
      const act = btn.dataset.lang === currentLang;
      btn.classList.toggle('active', act);
      btn.setAttribute('aria-pressed', act ? 'true' : 'false');
    });
  }
  setTxt('newSessionBtn', 'new_creation');
  if (typeof activeView !== 'undefined' && activeView === 'models') setTxt('topTitle', 'models');
  else if (typeof activeView !== 'undefined' && activeView === 'tasks') setTxt('topTitle', 'tasks');
  else if (typeof activeView !== 'undefined' && activeView === 'monitor') setTxt('topTitle', 'monitor');
  else if (!activeSessionId) setTxt('topTitle', 'top_new');
  setTxt('heroTitle', 'hero_title');
  const hintEl = document.getElementById('hintLine');
  if (hintEl) hintEl.innerHTML = i18n('hint_line');
  setTxt('pillImage', 'img_chip');
  setTxt('pillVideo', 'video_chip');
  setTxt('pillChat', 'chat_chip');
  setTxt('liveLaunchTxt', 'live_btn');
  const liveLaunchBtn = document.getElementById('liveLaunchBtn');
  if (liveLaunchBtn) liveLaunchBtn.title = i18n('live_start_title');
  const liveCfgBtn = document.getElementById('liveCfgBtn');
  if (liveCfgBtn) {
    liveCfgBtn.title = i18n('live_cfg_title');
    liveCfgBtn.setAttribute('aria-label', i18n('live_cfg_title'));
  }
  setTxt('cvPopTitle', 'pop_title');
  const cvDrawerEl = document.getElementById('cvDrawer');
  if (cvDrawerEl) cvDrawerEl.setAttribute('aria-label', i18n('pop_title'));
  const cvQuickPopEl = document.getElementById('cvQuickPop');
  if (cvQuickPopEl) cvQuickPopEl.setAttribute('aria-label', i18n('voice_dev_picker')FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW());
  const ovRegionEl = document.getElementById('screenOverlayBar');
  if (ovRegionEl) ovRegionEl.setAttribute('aria-label', i18n('voice_overlay_region'));
  const ovPrevImgEl = document.getElementById('ovPreviewImg');
  if (ovPrevImgEl) ovPrevImgEl.alt = i18n('voice_overlay_preview_alt');
  ['cvPopCloseBtn', 'cvQuickCloseBtn', 'cvNoticeCloseBtn'].forEach(id => {
    const b = document.getElementById(id);
    if (b) {
      b.title = i18n('pop_close');
      b.setAttribute('aria-label', i18n('pop_close'));
    }
  });
  setTxt('cvStartTxt', 'voice_stop');
  const startBtnEl = document.getElementById('cvStartBtn');
  if (startBtnEl) startBtnEl.title = i18n('voice_end_call');
  setTxt('cvInterruptTxt', 'voice_interrupt');
  const intBtnEl = document.getElementById('cvInterruptBtn');
  if (intBtnEl) intBtnEl.title = i18n('voice_interrupt_title');
  const micMenuEl = document.getElementById('cvMicMenuBtn');
  if (micMenuEl) {
    micMenuEl.title = i18n('voice_mic_picker');
    micMenuEl.setAttribute('aria-label', i18n('voice_mic_picker'));
  }
  const camMenuEl = document.getElementById('cvCamMenuBtn');
  if (camMenuEl) {
    camMenuEl.title = i18n('voice_cam_picker');
    camMenuEl.setAttribute('aria-label', i18n('voice_cam_picker'));
  }
  setTxt('cvSnapTxt', 'voice_snap');
  const stopCamBtnEl = document.getElementById('cvStopCamBtn');
  if (stopCamBtnEl) {
    stopCamBtnEl.title = i18n('voice_stop_video_src');
    stopCamBtnEl.setAttribute('aria-label', i18n('voice_stop_video_src'));
  }
  const cfgBtnEl = document.getElementById('cvCfgBtn');
  if (cfgBtnEl) {
    cfgBtnEl.title = i18n('voice_audio');
    cfgBtnEl.setAttribute('aria-label', i18n('voice_audio'));
  }
  setTxt('ovStopShareTxt', 'voice_screen_stop');
  setTxt('ovEndTxt', 'voice_stop');
  setTxt('ovPreviewTitle', 'voice_overlay_model_sees');
  const ovStopEl = document.getElementById('ovStopShareBtn');
  if (ovStopEl) ovStopEl.title = i18n('voice_screen_stop');
  const ovEndEl = document.getElementById('ovEndBtn');
  if (ovEndEl) ovEndEl.title = i18n('voice_end_call');
  const ovOpenEl = document.getElementById('ovOpenStudioBtn');
  if (ovOpenEl) {
    ovOpenEl.title = i18n('voice_overlay_open_studio');
    ovOpenEl.setAttribute('aria-label', i18n('voice_overlay_open_studio'));
  }
  const ovPrevEl = document.getElementById('ovPreviewBtn');
  if (ovPrevEl) {
    ovPrevEl.title = i18n('voice_overlay_show_preview');
    ovPrevEl.setAttribute('aria-label', i18n('voice_overlay_show_preview'));
  }
  const ovPrevCloseEl = document.getElementById('ovPreviewCloseBtn');
  if (ovPrevCloseEl) {
    ovPrevCloseEl.title = i18n('voice_cam_hide');
    ovPrevCloseEl.setAttribute('aria-label', i18n('voice_cam_hide'));
  }
  const ovPopoutEl = document.getElementById('ovPopoutBtn');
  if (ovPopoutEl) {
    ovPopoutEl.title = i18n('voice_overlay_popout');
    ovPopoutEl.setAttribute('aria-label', i18n('voice_overlay_popout'));
  }
  const ovIntEl = document.getElementById('ovInterruptBtn');
  if (ovIntEl) {
    ovIntEl.title = i18n('voice_interrupt_title');
    ovIntEl.setAttribute('aria-label', i18n('voice_interrupt'));
  }
  setTxt('cvMicLbl', 'voice_mic');
  setTxt('cvSpkLbl', 'voice_headset');
  setTxt('cvCamLbl', 'voice_camera');
  setTxt('cvTestSpkBtn', 'voice_test');
  setTxt('cvCamPreviewBtn', chatVoice.camActive ? 'voice_cam_hide' : 'voice_preview');
  setTxt('cvEngineLbl', 'voice_engine');
  setTxt('cvAdvSummary', 'voice_advanced');
  setTxt('cvWsLbl', 'voice_ws_url');
  setTxt('cvHeavyLbl', 'voice_heavy_model');
  setTxt('cvLangLbl', 'voice_lang');
  const cvLangEl = document.getElementById('cvLangSel');
  if (cvLangEl) {
    let savedCv = {};
    try { savedCv = JSON.parse(localStorage.getItem(CV_STORAGE_KEY) || '{}'); } catch (e) {}
    if (!savedCv.lang && ['fr', 'en', 'es'].includes(currentLang)) {
      cvLangEl.value = currentLang;
    }
  }
  const engSel = document.getElementById('cvEngineSel');
  if (engSel && engSel.options.length === 3) {
    engSel.options[0].textContent = i18n('voice_engine_local');
    engSel.options[1].textContent = i18n('voice_engine_ws');
    engSel.options[2].textContent = i18n('voice_engine_custom');
  }
  const lanH = document.getElementById('lanEndpointsHeading');
  if (lanH) lanH.textContent = i18n('lan_endpoints_title');
  const lanSub = document.getElementById('lanEndpointsSub');
  if (lanSub) lanSub.textContent = i18n('lan_endpoints_sub');
  setTxt('addEpBtn', 'lan_add_btn');
  setTxt('probeAllEpBtn', 'lan_probe_all');
  const sendBtn = document.getElementById('sendBtn');
  if (sendBtn) {
    sendBtn.title = i18n('send_title');
    sendBtn.setAttribute('aria-label', i18n('send_title'));
  }
  const ps = document.getElementById('presetSelect');
  if (ps && ps.options.length === 5) {
    ps.options[0].textContent = i18n('preset_fast');
    ps.options[1].textContent = i18n('preset_sharp');
    ps.options[2].textContent = i18n('preset_hd');
    ps.options[3].textContent = i18n('preset_land');
    ps.options[4].textContent = i18n('preset_port');
  }
  const modelsH = document.querySelector('#view-models h2');
  if (modelsH) modelsH.textContent = i18n('models');
  const modelsSub = document.querySelector('#view-models .desc');
  if (modelsSub) modelsSub.textContent = i18n('models_sub');
  const discH = document.getElementById('discoverHeading');
  if (discH) discH.textContent = i18n('discover_title');
  setTxt('tabInstalledBtn', 'tab_installed');
  setTxt('tabDiscoverBtn', 'tab_discover');
  setTxt('tabNetworkBtn', 'tab_network');
  setTxt('fltAllBtn', 'flt_all');
  setTxt('fltInstBtn', 'flt_installed');
  setTxt('fltChatBtn', 'chat_chip');
  setTxt('fltImgBtn', 'img_chip');
  setTxt('fltVidBtn', 'video_chip');
  setTxt('fltOmniBtn', 'kind_omni');
  const catSearchEl = document.getElementById('catalogSearch');
  if (catSearchEl) catSearchEl.placeholder = i18n('cat_search_ph');
  const attachBtn = document.getElementById('attachImgBtn');
  if (attachBtn) {
    const k = chatVoice.active ? 'attach_img_live' : 'attach_img';
    attachBtn.title = i18n(k);
    attachBtn.setAttribute('aria-label', i18n(k));
  }
  setTxt('authTitle', 'auth_title');
  setTxt('authDesc', 'auth_desc');
  setTxt('authSubmitBtn', 'auth_connect');
  const authInp = document.getElementById('authTokenInput');
  if (authInp) authInp.placeholder = i18n('auth_placeholder');
  if (pendingImage) renderAttachPreview();
  const sbLabel = document.querySelector('.sb-label');
  if (sbLabel) sbLabel.textContent = i18n('recent');
  const expSpan = document.querySelector('#expertSwitch > span');
  if (expSpan) expSpan.textContent = i18n('expert_mode');
  const navMap = { models: 'models', tasks: 'tasks', monitor: 'monitor' };
  const navIcon = { models: '\u25A3 ', tasks: '\u25F7 ', monitor: '\u25C9 ' };
  document.querySelectorAll('.nav-item[data-view]').forEach(btn => {
    const v = btn.dataset.view;
    if (navMap[v]) btn.textContent = navIcon[v] + i18n(navMap[v]);
  });
  document.querySelectorAll('.code-copy:not(.copied)').forEach(btn => {
    btn.textContent = i18n('code_copy');
  });
  updateGpuModeButtons();
  renderHistory();
  if (typeof activeView !== 'undefined' && activeView === 'models') {
    refreshModels();
    refreshEndpoints();
  }
  const micSelOpt0 = document.querySelector('#cvMicSel option[value=""]');
  if (micSelOpt0) micSelOpt0.textContent = i18n('voice_sys_mic');
  const spkSelOpt0 = document.querySelector('#cvSpkSel option[value=""]');
  if (spkSelOpt0) spkSelOpt0.textContent = i18n('voice_sys_headset');
  const camSelOpt0 = document.querySelector('#cvCamSel option[value=""]');
  if (camSelOpt0) camSelOpt0.textContent = i18n('voice_sys_cam');
  if (cvQuickMode) renderQuickPicker();
  setTaskMode(taskMode, { keepPopover: true, applyDefaults: false });
}

let taskMode = 'image';
let cvPopoverOpen = false;
let cvQuickMode = ''; // '' | 'cam' | 'audio'
let cvPopStatusTimer = null;
let gpuMode = 'cross';
let gpuCount = 0;
let gpuSingleMaxBytes = 0;
let gpuTotalVramBytes = 0;
let activeModelsTab = 'installed';
let catalogFilter = 'all';
let catalogQuery = '';
let catalogCache = [];
let modelsLoaded = false;
let modelState = { agnes: false, strata: false, klein: false, h3Image: false, h3Video: false };
let sessions = [];
let activeSessionId = null;
let activeView = 'home';
let endpointsCache = [];
const chatVoice = {
  active: false,
  ready: false,
  micMuted: false,
  aiSpeaking: false,
  camActive: false,
  camStream: null,
  screenActive: false,
  screenStream: null,
  defaultCam: '',
  mediaDevices: [],
  lastFrameSentAt: 0,
  ws: null,
  timer: null,
  micCtx: null,
  micStream: null,
  micSource: null,
  micNode: null,
  spkCtx: null,
  spkGain: null,
  activeSources: new Set(),
  nextPlayTime: 0,
  pcm16kQueue: [],
  pcm16kLen: 0,
  vadMs: 0,
  unitSeq: 0,
  inFlightCount: 0,
  inFlightSince: 0,
  pendingForceListen: false,
  suppressActive: false,
  suppressTargetInputId: '',
  suppressPendingCommits: 0,
  suppressDeadline: 0,
  interruptedUntil: 0,
  interruptedTimer: null,
  camExplicitDefault: false,
  micSwapGen: 0,
  modelFamily: '',
  activeBotBubble: null,
  activeTurnRecord: null,
  displayLocked: false,
  pendingPhotoForTranscript: '',
  pendingPhotoFrameB64: '',
  photoSeq: 0,
  voiceSessionGen: 0,
  camSessionGen: 0,
  screenSessionGen: 0,
  overlayCollapsed: false,
  overlayPreviewOpen: false,
  overlayCaption: '',
  overlayCaptionAt: 0,
  overlayPreviewTimer: null,
  overlaySyncAt: 0,
  overlaySyncTimer: null,
  micAutoSwapTimes: [],
  lastOverlaySizeKey: '',
  lastPreviewDataUrl: '',
  previewFrameSeq: 0,
  lastSentPreviewSeq: -1,
  tauriOverlayVisible: false,
  overlayDragInit: false,
  quickStatusMsg: '',
  quickStatusErr: false,
  lastEqLevel: 0,
  pipWin: null
};

function loadState() {
  let expert = false;
  try { expert = localStorage.getItem(EXPERT_KEY) === '1'; } catch (e) {}
  document.body.classList.toggle('expert', expert);
  const sw = document.getElementById('expertSwitch');
  if (sw) sw.setAttribute('aria-checked', expert ? 'true' : 'false');
  try {
    const raw = JSON.parse(localStorage.getItem(STORE_KEY) || '[]');
    sessions = Array.isArray(raw)
      ? raw.filter(s => s && typeof s.id === 'string' && typeof s.title === 'string' && Array.isArray(s.turns))
      : [];
  } catch (e) { sessions = []; }
  renderHistory();
}

function saveSessions() {
  const slim = sessions.slice(0, 30);
  try {
    localStorage.setItem(STORE_KEY, JSON.stringify(slim));
  } catch (e) {
    try {
      const noImgs = slim.map(s => ({
        ...s,
        turns: (s.turns || []).map(t => (t && t.image_preview ? { ...t, image_preview: undefined } : t))
      }));
      localStorage.setItem(STORE_KEY, JSON.stringify(noImgs));
    } catch (e2) {}
  }
}

function toggleExpertMode() {
  const on = !document.body.classList.contains('expert');
  document.body.classList.toggle('expert', on);
  updateGpuModeButtons();
  const sw = document.getElementById('expertSwitch');
  if (sw) sw.setAttribute('aria-checked', on ? 'true' : 'false');
  try { localStorage.setItem(EXPERT_KEY, on ? '1' : '0'); } catch (e) {}
  if (!on) {
    document.getElementById('advDrawer').classList.add('hidden');
    document.getElementById('advBtn').classList.remove('open');
    if (activeView === 'monitor' || activeView === 'tasks') showView('home');
    if (activeModelsTab === 'network') setModelsTab('installed');
  }
  updateModelSub();
  syncLiveChrome(false);
  if (activeView === 'models') refreshModels();
}

function toggleSidebar() {
  const sb = document.getElementById('sidebar');
  const openBtn = document.getElementById('openSbBtn');
  sb.classList.toggle('collapsed');
  openBtn.style.display = sb.classList.contains('collapsed') ? 'inline-flex' : 'none';
}

function showView(name) {
  activeView = name;
  setCvPopoverOpen(false);
  setQuickPicker('');
  clearCvNotice();
  ['home','models','monitor','tasks'].forEach(v => {
    const el = document.getElementById('view-' + v);
    if (el) el.classList.toggle()FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW('hidden', v !== name);
  });
  document.querySelectorAll('.nav-item').forEach(b => {
    b.classList.toggle('active', b.dataset.view === name);
  });
  if (name === 'tasks') {
    setTxt('topTitle', 'tasks');
    refreshTasks();
  } else if (name === 'models') {
    setTxt('topTitle', 'models');
    refreshModels();
    refreshEndpoints();
  } else if (name === 'monitor') {
    setTxt('topTitle', 'monitor');
    refreshGpus();
  } else {
    const active = sessions.find(x => x.id === activeSessionId);
    if (active && active.title) {
      document.getElementById('topTitle').textContent = active.title;
    } else {
      setTxt('topTitle', 'top_new');
    }
  }
}

function deleteSession(id) {
  if (activeSessionId === id) abortActiveMiniCpmTurn();
  const target = sessions.find(s => s.id === id);
  if (target && Array.isArray(target.turns)) {
    target.turns.forEach(t => {
      if (t && t.job_id && activeJobTimers.has(t.job_id)) {
        clearInterval(activeJobTimers.get(t.job_id));
        activeJobTimers.delete(t.job_id);
      }
    });
  }
  sessions = sessions.filter(s => s.id !== id);
  saveSessions();
  if (activeSessionId === id) {
    newSession();
  } else {
    renderHistory();
  }
}

function renderHistory() {
  const list = document.getElementById('historyList');
  list.innerHTML = '';
  if (!sessions.length) {
    const empty = document.createElement('div');
    empty.style.cssText = 'padding:8px 10px;font-size:12px;color:var(--subtle)';
    empty.textContent = i18n('no_creations');
    list.appendChild(empty);
    return;
  }
  sessions.forEach(s => {
    const row = document.createElement('div');
    row.className = 'hist-row' + (s.id === activeSessionId ? ' active' : '');
    const btn = document.createElement('button');
    btn.className = 'hist-item' + (s.id === activeSessionId ? ' active' : '');
    btn.type = 'button';
    btn.addEventListener('click', () => openSession(s.id));
    const titleSpan = document.createElement('span');
    titleSpan.className = 't';
    titleSpan.textContent = s.title;
    const countEl = document.createElement('small');
    countEl.textContent = String(s.turns ? s.turns.length : 0);
    btn.appendChild(titleSpan);
    btn.appendChild(countEl);
    const delBtn = document.createElement('button');
    delBtn.className = 'hist-del';
    delBtn.type = 'button';
    delBtn.textContent = '\u00d7';
    delBtn.title = i18n('delete_session');
    delBtn.setAttribute('aria-label', i18n('delete_session'));
    delBtn.addEventListener('click', ev => {
      ev.stopPropagation();
      deleteSession(s.id);
    });
    row.appendChild(btn);
    row.appendChild(delBtn);
    list.appendChild(row);
  });
}

function escapeHtml(str) {
  return String(str).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#39;');
}

/* --- Offline Rich Markdown, Syntax Highlighting & LaTeX Math Renderer --- */
const CODE_LANG_MAP = Object.assign(Object.create(null), {
  py: 'python', python: 'python', python3: 'python',
  html: 'html', htm: 'html', xml: 'html', svg: 'html',
  css: 'css', scss: 'css', less: 'css',
  js: 'js', javascript: 'js', jsx: 'js', ts: 'js', typescript: 'js', tsx: 'js', mjs: 'js',
  json: 'json', jsonc: 'json',
  c: 'cpp', h: 'cpp', cpp: 'cpp', cxx: 'cpp', cc: 'cpp', hpp: 'cpp', cu: 'cpp', cuda: 'cpp', cuh: 'cpp',
  rs: 'cpp', rust: 'cpp', go: 'cpp', java: 'cpp', cs: 'cpp',
  sh: 'sh', bash: 'sh', zsh: 'sh', shell: 'sh', ps1: 'sh', powershell: 'sh', yaml: 'sh', yml: 'sh', sql: 'sh'
});

const CODE_KEYWORDS = Object.assign(Object.create(null), {
  python: new Set([
    'and','as','assert','async','await','break','class','continue','def','del','elif','else','except',
    'finally','for','from','global','if','import','in','is','lambda','match','case','nonlocal','not',
    'or','pass','raise','return','try','while','with','yield'
  ]),
  js: new Set([
    'async','await','break','case','catch','class','const','continue','debugger','default','delete',
    'do','else','export','extends','finally','for','from','function','if','import','in','instanceof',
    'let','new','of','return','static','super','switch','this','throw','try','typeof','var','void',
    'while','with','yield','interface','type','enum','implements','private','public','protected','readonly'
  ]),
  cpp: new Set([
    'alignas','alignof','auto','break','case','catch','class','const','constexpr','consteval','continue',
    'default','delete','do','else','enum','explicit','extern','for','friend','goto','if','inline',
    'mutable','namespace','new','noexcept','operator','private','protected','public','register','return',
    'sizeof','static','static_assert','struct','switch','template','this','throw','try','typedef',
    'typename','union','using','virtual','volatile','while','fn','let','mut','pub','impl','trait','match',
    'func','package','defer','chan','select','range','go'
  ]),
  sh: new Set([
    'if','then','else','elif','fi','for','in','do','done','while','until','case','esac','function',
    'local','export','return','exit','set','unset','readonly','shift','SELECT','FROM','WHERE','JOIN',
    'LEFT','RIGHT','INNER','GROUP','ORDER','BY','INSERT','INTO','VALUES','UPDATE','DELETE','CREATE','TABLE','AS','AND','OR','NOT'
  ])
});

const CODE_BUILTINS = Object.assign(Object.create(null), {
  python: new Set([
    'int','float','str','bool','list','dict','tuple','set','bytes','object','type','print','len',
    'range','enumerate','zip','map','filter','sum','min','max','abs','sorted','reversed','open',
    'isinstance','issubclass','hasattr','getattr','setattr','super','self','cls','Exception','ValueError',
    'TypeError','KeyError','RuntimeError','StopIteration','any','all','round','format','input','id','hash'
  ]),
  js: new Set([
    'console','window','document','Math','JSON','Date','Array','Object','String','Number','Boolean',
    'Promise','Set','Map','WeakMap','Symbol','RegExp','Error','URL','fetch','setTimeout','setInterval',
    'clearTimeout','clearInterval','requestAnimationFrame','HTMLElement','Event','parseInt','parseFloat',
    'isNaN','isFinite','Infinity'
  ]),
  cpp: new Set([
    'void','bool','char','short','int','long','float','double','signed','unsigned','size_t','ptrdiff_t',
    'int8_t','int16_t','int32_t','int64_t','uint8_t','uint16_t','uint32_t','uint64_t','float2','float4',
    'std','string','vector','map','unordered_map','unique_ptr','shared_ptr','span','optional','printf',
    '__global__','__device__','__host__','__shared__','__forceinline__','__restrict__','dim3','cudaStream_t',
    'cudaError_t','threadIdx','blockIdx','blockDim','gridDim'
  ]),
  sh: new Set([
    'echo','printf','cd','ls','grep','sed','awk','find','curl','git','python3','node','cmake','mkdir','rm','cp','mv','chmod','cat'
  ])
});

const CODE_LITERALS = new Set([
  'True','False','None','true','false','null','undefined','NaN','nullptr','NULL','nil'
]);

function normalizeCodeLang(langRaw) {
  const clean = String(langRaw || '').trim().toLowerCase().replace(/[^a-z0-9_+#-]/g, '');
  return {
    label: clean || 'code',
    family: CODE_LANG_MAP[clean] || 'plain'
  };
}

function tokSpan(cls, txt) {
  return cls ? ('<span class="' + cls + '">' + escapeHtml(txt) + '</span>') : escapeHtml(txt);
}

function highlightCssCode(src) {
  const n = src.length;
  let out = '';
  let i = 0;
  let depth = 0;
  let inValue = false;

  while (i < n) {
    const ch = src[i];
    if (ch === '/' && src[i + 1] === '*') {
      let j = src.indexOf('*/', i + 2);
      j = j === -1 ? n : j + 2;
      out += tokSpan('tok-com', src.slice(i, j));
      i = j;
      continue;
    }
    if (ch === '"' || ch === "'") {
      let j = i + 1;
      while (j < n && src[j] !== ch) {
        if (src[j] === '\\' && j + 1 < n) j += 2;
        else j++;
      }
      if (j < n) j++;
      out += tokSpan('tok-str', src.slice(i, j));
      i = j;
      continue;
    }
    if (ch === '{') { depth++; inValue = false; out += tokSpan('tok-op', ch); i++; continue; }
    if (ch === '}') { depth = Math.max(0, depth - 1); inValue = false; out += tokSpan('tok-op', ch); i++; continue; }
    if (ch === ';' || ch === '\n') {
      if (ch === ';') inValue = false;
      out += ch === ';' ? tokSpan('tok-op', ch) : ch;
      i++;
      continue;
    }
    if (ch === ':' && depth > 0 && !inValue) {
      inValue = true;
      out += tokSpan('tok-op', ch);
      i++;
      continue;
    }
    if (ch === '@' && /[a-zA-Z-]/.test(src[i + 1] || '')) {
      let j = i + 1;
      while (j < n && /[a-zA-Z0-9_-]/.test(src[j])) j++;
      out += tokSpan('tok-kw', src.slice(i, j));
      i = j;
      continue;
    }
    if (ch === '#' && /[0-9a-fA-F]{3,8}\b/.test(src.slice(i + 1, i + 9)) && inValue) {
      let j = i + 1;
      while (j < n && /[0-9a-fA-F]/.test(src[j])) j++;
      out += tokSpan('tok-num', src.slice(i, j));
      i = j;
      continue;
    }
    if (inValue && (/[0-9]/.test(ch) || (ch === '.' && /[0-9]/.test(src[i + 1] || '')) || (ch === '-' && /[0-9.]/.test(src[i + 1] || '')))) {
      let j = i + 1;
      while (j < n && /[0-9.]/.test(src[j])) j++;
      while (j < n && /[a-zA-Z%]/.test(src[j])) j++;
      out += tokSpan('tok-num', src.slice(i, j));
      i = j;
      continue;
    }
    if (depth === 0 && (ch === '.' || ch === '#') && /[a-zA-Z_-]/.test(src[i + 1] || '')) {
      let j = i + 1;
      while (j < n && /[a-zA-Z0-9_-]/.test(src[j])) j++;
      out += tokSpan(ch === '.' ? 'tok-fn' : 'tok-attr', src.slice(i, j));
      i = j;
      continue;
    }
    if (/[a-zA-Z_-]/.test(ch)) {
      let j = i + 1;
      while (j < n && /[a-zA-Z0-9_-]/.test(src[j])) j++;
      const word = src.slice(i, j);
      if (depth > 0 && !inValue) {
        let k = j;
        while (k < n && (src[k] === ' ' || src[k] === '\t')) k++;
        out += tokSpan(src[k] === ':' ? 'tok-prop' : 'tok-fn', word);
      } else if (depth > 0 && inValue) {
        out += tokSpan(src[j] === '(' ? 'tok-fn' : 'tok-typ', word);
      } else {
        out += tokSpan('tok-tag', word);
      }
      i = j;
      continue;
    }
    out += escapeHtml(ch);
    i++;
  }
  return out;
}

function highlightHtmlTag(tagSrc) {
  const n = tagSrc.length;
  let out = '';
  let i = 0;
  if (tagSrc.startsWith('</')) {
    out += tokSpan('tok-op', '</');
    i = 2;
  } else if (tagSrc.startsWith('<')) {
    out += tokSpan('tok-op', '<');
    i = 1;
  }
  let nameStart = i;
  while (i < n && /[a-zA-Z0-9:_-]/.test(tagSrc[i])) i++;
  if (i > nameStart) out += tokSpan('tok-tag', tagSrc.slice(nameStart, i));

  while (i < n) {
    const ch = tagSrc[i];
    if (ch === '/' && tagSrc[i + 1] === '>') {
      out += tokSpan('tok-op', '/>');
      i += 2;
      continue;
    }
    if (ch === '>') {
      out += tokSpan('tok-op', '>');
      i++;
      continue;
    }
    if (ch === '"' || ch === "'") {
      let j = i + 1;
      while (j < n && tagSrc[j] !== ch) j++;
      if (j < n) j++;
      out += tokSpan('tok-str', tagSrc.slice(i, j));
      i = j;
      continue;
    }
    if (ch === '=') {
      out += tokSpan('tok-op', '=');
      i++;
      continue;
    }
    if (/[a-zA-Z0-9:@_.-]/.test(ch)) {
      let j = i + 1;
      while (j < n && /[a-zA-Z0-9:@_.-]/.test(tagSrc[j])) j++;
      out += tokSpan('tok-attr', tagSrc.slice(i, j));
      i = j;
      continue;
    }
    out += escapeHtml(ch);
    i++;
  }
  return out;
}

function highlightHtmlCode(src) {
  const n = src.length;
  const lowerSrc = src.toLowerCase();
  const openComment = '<' + '!--';
  const closeComment = '--' + '>';
  const closeScript = '<' + '/script>';
  const closeStyle = '<' + '/style>';
  let out = '';
  let i = 0;

  while (i < n) {
    if (src.startsWith(openComment, i)) {
      let j = src.indexOf(closeComment, i + 4);
      j = j === -1 ? n : j + 3;
      out += tokSpan('tok-com', src.slice(i, j));
      i = j;
      continue;
    }
    if (src.startsWith('<!', i)) {
      let j = src.indexOf('>', i + 2);
      j = j === -1 ? n : j + 1;
  )FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW(    out += tokSpan('tok-kw', src.slice(i, j));
      i = j;
      continue;
    }
    if (src[i] === '<' && /[a-zA-Z\/]/.test(src[i + 1] || '')) {
      let j = i + 1;
      let quote = '';
      while (j < n) {
        const c = src[j];
        if (quote) {
          if (c === quote) quote = '';
        } else if (c === '"' || c === "'") {
          quote = c;
        } else if (c === '>') {
          j++;
          break;
        }
        j++;
      }
      const tagStr = src.slice(i, j);
      out += highlightHtmlTag(tagStr);
      i = j;

      const lowerTag = tagStr.toLowerCase();
      if (/^<style\b/.test(lowerTag) && !lowerTag.endsWith('/>')) {
        const endIdx = lowerSrc.indexOf(closeStyle, i);
        const bodyEnd = endIdx === -1 ? n : endIdx;
        if (bodyEnd > i) {
          out += highlightCssCode(src.slice(i, bodyEnd));
          i = bodyEnd;
        }
      } else if (/^<script\b/.test(lowerTag) && !lowerTag.endsWith('/>')) {
        const endIdx = lowerSrc.indexOf(closeScript, i);
        const bodyEnd = endIdx === -1 ? n : endIdx;
        if (bodyEnd > i) {
          out += highlightGenericCode(src.slice(i, bodyEnd), 'js');
          i = bodyEnd;
        }
      }
      continue;
    }
    let j = i + 1;
    while (j < n && src[j] !== '<') j++;
    out += escapeHtml(src.slice(i, j));
    i = j;
  }
  return out;
}

function highlightGenericCode(src, family) {
  const n = src.length;
  const kwSet = CODE_KEYWORDS[family] || CODE_KEYWORDS.js;
  const biSet = CODE_BUILTINS[family] || CODE_BUILTINS.js;
  const hashComment = (family === 'python' || family === 'sh');
  const slashComment = (family === 'js' || family === 'cpp' || family === 'json' || family === 'plain');
  let out = '';
  let i = 0;

  while (i < n) {
    const ch = src[i];
    const next = src[i + 1] || '';

    if (hashComment && ch === '#') {
      let j = src.indexOf('\n', i);
      j = j === -1 ? n : j;
      out += tokSpan('tok-com', src.slice(i, j));
      i = j;
      continue;
    }
    if (family === 'cpp' && ch === '#') {
      let k = i - 1;
      while (k >= 0 && (src[k] === ' ' || src[k] === '\t')) k--;
      if (k < 0 || src[k] === '\n') {
        let j = i + 1;
        while (j < n && /[a-zA-Z0-9_]/.test(src[j])) j++;
        out += tokSpan('tok-kw', src.slice(i, j));
        i = j;
        continue;
      }
    }
    if (slashComment && ch === '/' && next === '/') {
      let j = src.indexOf('\n', i + 2);
      j = j === -1 ? n : j;
      out += tokSpan('tok-com', src.slice(i, j));
      i = j;
      continue;
    }
    if (slashComment && ch === '/' && next === '*') {
      let j = src.indexOf('*/', i + 2);
      j = j === -1 ? n : j + 2;
      out += tokSpan('tok-com', src.slice(i, j));
      i = j;
      continue;
    }
    if (family === 'python' && /^[frbuFRBU]{1,2}["']/.test(src.slice(i, i + 3))) {
      let qStart = i + 1;
      if (/[frbuFRBU]/.test(src[qStart])) qStart++;
      const q = src[qStart];
      const triple = src.slice(qStart, qStart + 3) === q + q + q;
      let j = qStart + (triple ? 3 : 1);
      while (j < n) {
        if (triple && src.slice(j, j + 3) === q + q + q) { j += 3; break; }
        if (!triple && src[j] === q) { j++; break; }
        if (src[j] === '\\' && j + 1 < n) j += 2;
        else j++;
      }
      out += tokSpan('tok-str', src.slice(i, j));
      i = j;
      continue;
    }
    if (ch === '"' || ch === "'" || (ch === '`' && (family === 'js' || family === 'sh'))) {
      const triple = (family === 'python' && ch !== '`' && src.slice(i, i + 3) === ch + ch + ch);
      let j = i + (triple ? 3 : 1);
      while (j < n) {
        if (triple && src.slice(j, j + 3) === ch + ch + ch) { j += 3; break; }
        if (!triple && src[j] === ch) { j++; break; }
        if (src[j] === '\\' && j + 1 < n) j += 2;
        else if (!triple && ch !== '`' && src[j] === '\n') break;
        else j++;
      }
      const strTok = src.slice(i, j);
      if (family === 'json') {
        let k = j;
        while (k < n && (src[k] === ' ' || src[k] === '\t')) k++;
        out += tokSpan(src[k] === ':' ? 'tok-prop' : 'tok-str', strTok);
      } else {
        out += tokSpan('tok-str', strTok);
      }
      i = j;
      continue;
    }
    if ((family === 'python' || family === 'js') && ch === '@' && /[a-zA-Z_]/.test(next)) {
      let j = i + 1;
      while (j < n && /[a-zA-Z0-9_.]/.test(src[j])) j++;
      out += tokSpan('tok-attr', src.slice(i, j));
      i = j;
      continue;
    }
    if (/[0-9]/.test(ch) && (i === 0 || !/[a-zA-Z0-9_]/.test(src[i - 1]))) {
      let j = i + 1;
      if (ch === '0' && /[xXbBoO]/.test(src[j] || '')) {
        j++;
        while (j < n && /[0-9a-fA-F_]/.test(src[j])) j++;
      } else {
        while (j < n && /[0-9_]/.test(src[j])) j++;
        if (src[j] === '.' && /[0-9]/.test(src[j + 1] || '')) {
          j++;
          while (j < n && /[0-9_]/.test(src[j])) j++;
        }
        if (/[eE]/.test(src[j] || '')) {
          let k = j + 1;
          if (src[k] === '+' || src[k] === '-') k++;
          if (/[0-9]/.test(src[k] || '')) {
            j = k + 1;
            while (j < n && /[0-9_]/.test(src[j])) j++;
          }
        }
        while (j < n && /[uUlLfFjJ]/.test(src[j])) j++;
      }
      out += tokSpan('tok-num', src.slice(i, j));
      i = j;
      continue;
    }
    if (/[a-zA-Z_$]/.test(ch)) {
      let j = i + 1;
      while (j < n && /[a-zA-Z0-9_$]/.test(src[j])) j++;
      const word = src.slice(i, j);
      let cls = '';
      if (CODE_LITERALS.has(word)) cls = 'tok-num';
      else if (kwSet.has(word)) cls = 'tok-kw';
      else if (biSet.has(word)) cls = 'tok-typ';
      else {
        let k = j;
        while (k < n && (src[k] === ' ' || src[k] === '\t')) k++;
        if (src[k] === '(') cls = 'tok-fn';
        else if (/^[A-Z][a-zA-Z0-9_]*$/.test(word) && word.length > 1) cls = 'tok-typ';
      }
      out += tokSpan(cls, word);
      i = j;
      continue;
    }
    out += escapeHtml(ch);
    i++;
  }
  return out;
}

function highlightCodeHtml(code, langRaw) {
  const { family } = normalizeCodeLang(langRaw);
  if (family === 'html') return highlightHtmlCode(code);
  if (family === 'css') return highlightCssCode(code);
  return highlightGenericCode(code, family);
}

/* --- Recursive-Descent Offline LaTeX Math Renderer --- */
const MATH_SYMBOLS = Object.assign(Object.create(null), {
  alpha: '\u03B1', beta: '\u03B2', gamma: '\u03B3', delta: '\u03B4', epsilon: '\u03F5',
  varepsilon: '\u03B5', zeta: '\u03B6', eta: '\u03B7', theta: '\u03B8', vartheta: '\u03D1',
  iota: '\u03B9', kappa: '\u03BA', lambda: '\u03BB', mu: '\u03BC', nu: '\u03BD',
  xi: '\u03BE', pi: '\u03C0', varpi: '\u03D6', rho: '\u03C1', varrho: '\u03F1',
  sigma: '\u03C3', varsigma: '\u03C2', tau: '\u03C4', upsilon: '\u03C5', phi: '\u03D5',
  varphi: '\u03C6', chi: '\u03C7', psi: '\u03C8', omega: '\u03C9',
  Gamma: '\u0393', Delta: '\u0394', Theta: '\u0398', Lambda: '\u039B', Xi: '\u039E',
  Pi: '\u03A0', Sigma: '\u03A3', Upsilon: '\u03A5', Phi: '\u03A6', Psi: '\u03A8', Omega: '\u03A9',
  pm: '\u00B1', mp: '\u2213', times: '\u00D7', cdot: '\u00B7', div: '\u00F7', ast: '\u2217',
  star: '\u22C6', circ: '\u2218', bullet: '\u2022', oplus: '\u2295', otimes: '\u2297',
  le: '\u2264', leq: '\u2264', ge: '\u2265', geq: '\u2265', ne: '\u2260', neq: '\u2260',
  approx: '\u2248', equiv: '\u2261', cong: '\u2245', sim: '\u223C', simeq: '\u2243', propto: '\u221D',
  ll: '\u226A', gg: '\u226B',
  infty: '\u221E', partial: '\u2202', nabla: '\u2207', hbar: '\u210F', ell: '\u2113',
  Re: '\u211C', Im: '\u2111', aleph: '\u2135', wp: '\u2118',
  to: '\u2192', rightarrow: '\u2192', leftarrow: '\u2190', leftrightarrow: '\u2194',
  Rightarrow: '\u21D2', Leftarrow: '\u21D0', Leftrightarrow: '\u21D4', implies: '\u27F9',
  iff: '\u27FA', mapsto: '\u21A6', uparrow: '\u2191', downarrow: '\u2193',
  in: '\u2208', notin: '\u2209', ni: '\u220B', subset: '\u2282', subseteq: '\u2286',
  supset: '\u2283', supseteq: '\u2287', cup: '\u222A', cap: '\u2229', setminus: '\u2216',
  emptyset: '\u2205', varnothing: '\u2205',
  forall: '\u2200', exists: '\u2203', nexists: '\u2204', neg: '\u00AC', lnot: '\u00AC',
  land: '\u2227', lor: '\u2228', wedge: '\u2227', vee: '\u2228',
  perp: '\u22A5', parallel: '\u2225', angle: '\u2220', triangle: '\u25B3', square: '\u25A1',
  degree: '\u00B0', prime: '\u2032', therefore: '\u2234', because: '\u2235',
  dots: '\u2026', ldots: '\u2026', cdots: '\u22EF', vdots: '\u22EE', ddots: '\u22F1',
  langle: '\u27E8', rangle: '\u27E9', lfloor: '\u230A', rfloor: '\u230B', lceil: '\u2308', rceil: '\u2309',
  quad: '\u2003', qquad: '\u2003\u2003'
});

const MATH_BIGOPS = Object.assign(Object.create(null), {
  sum: '\u2211', prod: '\u220F', coprod: '\u2210',
  int: '\u222B', iint: '\u222C', iiint: '\u222D', oint: '\u222E',
  bigcup: '\u22C3', bigcap: '\u22C2', bigoplus: '\u2295', bigotimes: '\u2297',
  lim: 'lim', sup: 'sup', inf: 'inf', max: 'max', min: 'min'
});

const MATH_FUNCS = new Set([
  'sin','cos','tan','cot','sec','csc','arcsin','arccos','arctan',
  'sinh','cosh','tanh','ln','log','exp','det','gcd','deg','arg','dim','ker','hom','Pr','mod','pmod','sgn','tr'
]);

const MATH_BB = Object.assign(Object.create(null), {
  R: '\u211D', N: '\u2115', Z: '\u2124', Q: '\u211A', C: '\u2102', H: '\u210D', P: '\u2119', E: '\uD835\uDD3C'
});

const MATH_DELIMS = Object.assign(Object.create(null), {
  pmatrix: ['(', ')'], bmatrix: ['[', ']'], Bmatrix: ['{', '}'],
  vmatrix: ['|', '|'], Vmatrix: ['\u2016', '\u2016'], cases: ['{', '']
});

const MATH_SPACED_OPS = new Set([
  'pm','mp','times','cdot','div','le','leq','ge','geq','ne','neq','approx','equiv','cong','sim','simeq',
  'propto','to','rightarrow','leftarrow','leftrightarrow','Rightarrow','Leftarrow','Leftrightarrow','implies',
  'iff','mapsto','in','notin','subset','subseteq','supset','supseteq','cup','cap','land','lor'
]);

function renderLatexMathHtml(rawTex, isDisplay) {
  const src = String(rawTex || '').trim();
  if (!src) return '';
  let steps = 0;
  const MAX_STEPS = 4000;
  const MAX_DEPTH = 24;
  const MAX_TABLE_PARTS = 128;

  const splitTopLevel = (body, sep) => {
    const parts = [];
    let cur = '';
    let brace = 0;
    let envDepth = 0;
    for (let k = 0; k < body.length; k++) {
      if (body.startsWith('\\begin{', k)) envDepth++;
      else if (body.startsWith('\\end{', k) && envDepth > 0) envDepth--;
      if (body[k] === '{' && body[k - 1] !== '\\') brace++;
      else if (body[k] === '}' && body[k - 1] !== '\\' && brace > 0) brace--;
      if (brace === 0 && envDepth === 0 && body.startsWith(sep, k)) {
        parts.push(cur);
        if (parts.length >= MAX_TABLE_PARTS) return parts;
        cur = '';
        k += sep.length - 1;
        continue;
      }
      cur += body[k];
    }
    parts.push(cur);
    return parts;
  };

  function parseLatexSub(text, disp, depth, checkLimit) {
    if (depth >= MAX_DEPTH || !text) return escapeHtml(text || '');
    let p = 0;
    const len = text.length;
    let out = '';

    const skipW = () => {
      while (p < len && (text[p] === ' ' || text[p] === '\t' || text[p] === '\n' || text[p] === '\r')) p++;
    };
    const readGroup = (o, c) => {
      skipW();
      if (p >= len || text[p] !== o) return null;
      p++;
      const st = p;
      let d = 1;
      while (p < len && d > 0) {
        if (text[p] === '\\' && p + 1 < len) { p += 2; continue; }
        if (text[p] === o) d++;
        else if (text[p] === c) d--;
        if (d > 0) p++;
      }
      const res = text.slice(st, p);
      if (p < len && text[p] === c) p++;
      return res;
    };
    const readArg = () => {
      skipW();
      if (p >= len) return '';
      if (text[p] === '{') return readGroup('{', '}') || '';
      if (text[p] === '\\') {
        const st = p++;
        if (p < len && /[a-zA-Z]/.test(text[p])) {
          while (p < len && /[a-zA-Z]/.test(text[p])) p++;
        } else if (p < len) {
          p++;
        }
        return text.s)FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW(lice(st, p);
      }
      return text[p++];
    };

    const readScriptPair = () => {
      let sub = null;
      let sup = null;
      for (let t = 0; t < 2; t++) {
        skipW();
        if (text.startsWith('\\limits', p)) { p += 7; skipW(); }
        else if (text.startsWith('\\nolimits', p)) { p += 9; skipW(); }
        if (p < len && text[p] === '_' && sub === null) {
          p++;
          sub = readArg();
        } else if (p < len && text[p] === '^' && sup === null) {
          p++;
          sup = readArg();
        } else {
          break;
        }
      }
      return { sub, sup };
    };

    const attachScripts = (atomHtml, isBigOp) => {
      const { sub, sup } = readScriptPair();
      if (sub === null && sup === null) return atomHtml;
      const subH = sub !== null ? parseLatexSub(sub, false, depth + 1, checkLimit) : '';
      const supH = sup !== null ? parseLatexSub(sup, false, depth + 1, checkLimit) : '';
      if (isBigOp && disp) {
        return '<span class="m-bigop">' +
          (sup !== null ? '<span class="m-bigop-up">' + supH + '</span>' : '') +
          '<span class="m-bigop-sym">' + atomHtml + '</span>' +
          (sub !== null ? '<span class="m-bigop-lo">' + subH + '</span>' : '') +
          '</span>';
      }
      if (sub !== null && sup !== null) {
        return atomHtml + '<span class="m-subsup"><span>' + supH + '</span><span>' + subH + '</span></span>';
      }
      if (sup !== null) return atomHtml + '<sup class="m-sup">' + supH + '</sup>';
      return atomHtml + '<sub class="m-sub">' + subH + '</sub>';
    };

    while (p < len) {
      if (checkLimit()) break;
      const ch = text[p];

      if (ch === ' ' || ch === '\t' || ch === '\n' || ch === '\r') {
        p++;
        continue;
      }

      if (ch === '{') {
        const inner = readGroup('{', '}');
        const innerHtml = parseLatexSub(inner || '', disp, depth + 1, checkLimit);
        out += attachScripts(innerHtml, false);
        continue;
      }

      if (ch === '}') { p++; continue; }

      if (ch === '^' || ch === '_') {
        const { sub, sup } = readScriptPair();
        if (sup !== null) out += '<sup class="m-sup">' + parseLatexSub(sup, false, depth + 1, checkLimit) + '</sup>';
        if (sub !== null) out += '<sub class="m-sub">' + parseLatexSub(sub, false, depth + 1, checkLimit) + '</sub>';
        continue;
      }

      if (ch === '\\') {
        p++;
        if (p >= len) break;
        const c1 = text[p];
        if (!/[a-zA-Z]/.test(c1)) {
          p++;
          if (c1 === '\\') out += '<br>';
          else if (c1 === ',' || c1 === ';') out += '&thinsp;';
          else if (c1 === ':') out += '&nbsp;';
          else if (c1 === '!') { /* negative thin space */ }
          else if (c1 === ' ') out += '&nbsp;';
          else if (c1 === '|') out += '\u2016';
          else out += escapeHtml(c1);
          continue;
        }
        const cmdStart = p;
        while (p < len && /[a-zA-Z]/.test(text[p])) p++;
        const cmd = text.slice(cmdStart, p);

        if (cmd === 'begin') {
          const env = (readGroup('{', '}') || '').trim();
          if (!env) {
            out += escapeHtml('\\begin');
            continue;
          }
          const beginTok = '\\begin{' + env + '}';
          const endTok = '\\end{' + env + '}';
          const isEscapedTok = (idx) => {
            let bs = 0;
            for (let q = idx - 1; q >= 0 && text[q] === '\\'; q--) bs++;
            return (bs & 1) === 1;
          };
          const findUnescaped = (tok, from) => {
            let pos = from;
            while (pos < len) {
              if (checkLimit()) return -1;
              const hit = text.indexOf(tok, pos);
              if (hit === -1) return -1;
              if (!isEscapedTok(hit)) return hit;
              pos = hit + 1;
            }
            return -1;
          };
          let endIdx = -1;
          let envDepth = 1;
          let scan = p;
          let nextBegin = findUnescaped(beginTok, scan);
          let nextEnd = findUnescaped(endTok, scan);
          while (scan < len && nextEnd !== -1) {
            if (checkLimit()) break;
            if (nextBegin !== -1 && nextBegin < nextEnd) {
              envDepth++;
              scan = nextBegin + beginTok.length;
              nextBegin = findUnescaped(beginTok, scan);
              if (nextEnd < scan) nextEnd = findUnescaped(endTok, scan);
            } else {
              envDepth--;
              if (envDepth === 0) {
                endIdx = nextEnd;
                break;
              }
              scan = nextEnd + endTok.length;
              nextEnd = findUnescaped(endTok, scan);
              if (nextBegin !== -1 && nextBegin < scan) nextBegin = findUnescaped(beginTok, scan);
            }
          }
          const body = endIdx === -1 ? text.slice(p) : text.slice(p, endIdx);
          p = endIdx === -1 ? len : endIdx + endTok.length;
          const rows = splitTopLevel(body.trim(), '\\\\');
          if (env === 'aligned' || env === 'align' || env === 'align*' || env === 'gather' || env === 'gather*' || env === 'equation' || env === 'equation*') {
            let tbl = '<table class="m-aligned">';
            for (let ri = 0; ri < rows.length; ri++) {
              if (checkLimit()) break;
              const cols = splitTopLevel(rows[ri], '&');
              let rowHtml = '';
              for (let ci = 0; ci < cols.length; ci++) {
                if (checkLimit()) break;
                rowHtml += '<td>' + parseLatexSub(cols[ci], disp, depth + 1, checkLimit) + '</td>';
              }
              tbl += '<tr>' + rowHtml + '</tr>';
            }
            tbl += '</table>';
            out += tbl;
          } else {
            const dl = MATH_DELIMS[env] || ['', ''];
            const cls = env === 'cases' ? 'm-mat m-cases' : 'm-mat';
            let tbl = '<table class="' + cls + '">';
            for (let ri = 0; ri < rows.length; ri++) {
              if (checkLimit()) break;
              if (!rows[ri].trim()) continue;
              const cols = splitTopLevel(rows[ri], '&');
              let rowHtml = '';
              for (let ci = 0; ci < cols.length; ci++) {
                if (checkLimit()) break;
                rowHtml += '<td>' + parseLatexSub(cols[ci], false, depth + 1, checkLimit) + '</td>';
              }
              tbl += '<tr>' + rowHtml + '</tr>';
            }
            tbl += '</table>';
            out += '<span class="m-mat-wrap">' +
              (dl[0] ? '<span class="m-delim">' + escapeHtml(dl[0]) + '</span>' : '') +
              tbl +
              (dl[1] ? '<span class="m-delim">' + escapeHtml(dl[1]) + '</span>' : '') +
              '</span>';
          }
          continue;
        }

        if (cmd === 'frac' || cmd === 'dfrac' || cmd === 'tfrac' || cmd === 'cfrac') {
          const num = readArg();
          const den = readArg();
          const html = '<span class="m-frac"><span class="m-num">' +
            parseLatexSub(num, false, depth + 1, checkLimit) +
            '</span><span class="m-den">' +
            parseLatexSub(den, false, depth + 1, checkLimit) +
            '</span></span>';
          out += attachScripts(html, false);
          continue;
        }

        if (cmd === 'binom') {
          const a = readArg();
          const b = readArg();
          const html = '<span class="m-mat-wrap"><span class="m-delim">(</span><span class="m-frac">' +
            '<span class="m-num" style="border-bottom:none">' + parseLatexSub(a, false, depth + 1, checkLimit) + '</span>' +
            '<span class="m-den">' + parseLatexSub(b, false, depth + 1, checkLimit) + '</span>' +
            '</span><span class="m-delim">)</span></span>';
          out += attachScripts(html, false);
          continue;
        }

        if (cmd === 'sqrt') {
          skipW();
          let rootIdx = null;
          if (p < len && text[p] === '[') rootIdx = readGroup('[', ']');
          const rad = readArg();
          const html = '<span class="m-sqrt">' +
            (rootIdx !== null ? '<span class="m-root-idx">' + parseLatexSub(rootIdx, false, depth + 1, checkLimit) + '</span>' : '') +
            '<svg class="m-rad-svg" viewBox="0 0 12 20" preserveAspectRatio="none" aria-hidden="true">' +
            '<polyline points="0.8,11.5 3.6,11.5 6.4,19 11.4,0.75 12,0.75" fill="none" stroke="currentColor" stroke-width="1.35" vector-effect="non-scaling-stroke" stroke-linejoin="round" stroke-linecap="round"/>' +
            '</svg><span class="m-radicand">' +
            parseLatexSub(rad, false, depth + 1, checkLimit) +
            '</span></span>';
          out += attachScripts(html, false);
          continue;
        }

        if (cmd === 'text' || cmd === 'textrm' || cmd === 'mbox' || cmd === 'operatorname') {
          const arg = readArg();
          out += attachScripts('<span class="m-rm">' + escapeHtml(arg) + '</span>', false);
          continue;
        }

        if (cmd === 'mathrm' || cmd === 'mathsf' || cmd === 'mathtt') {
          const arg = readArg();
          out += attachScripts('<span class="m-fn">' + escapeHtml(arg) + '</span>', false);
          continue;
        }

        if (cmd === 'mathbf' || cmd === 'boldsymbol' || cmd === 'bm') {
          const arg = readArg();
          out += attachScripts('<span class="m-bf">' + parseLatexSub(arg, false, depth + 1, checkLimit) + '</span>', false);
          continue;
        }

        if (cmd === 'mathbb') {
          const arg = readArg().trim();
          const mapped = arg.split('').map(c => MATH_BB[c] || c).join('');
          out += attachScripts('<span class="m-bf">' + escapeHtml(mapped) + '</span>', false);
          continue;
        }

        if (cmd === 'overline' || cmd === 'bar') {
          const arg = readArg();
          out += attachScripts('<span class="m-over">' + parseLatexSub(arg, false, depth + 1, checkLimit) + '</span>', false);
          continue;
        }

        if (cmd === 'underline') {
          const arg = readArg();
          out += attachScripts('<span class="m-under">' + parseLatexSub(arg, false, depth + 1, checkLimit) + '</span>', false);
          continue;
        }

        if (cmd === 'hat' || cmd === 'widehat' || cmd === 'tilde' || cmd === 'widetilde' || cmd === 'vec' || cmd === 'dot' || cmd === 'ddot') {
          const arg = readArg();
          const marks = { hat: '\u02C6', widehat: '\u02C6', tilde: '~', widetilde: '~', vec: '\u2192', dot: '\u02D9', ddot: '\u00A8' };
          out += attachScripts('<span class="m-accent"><span class="m-accent-mark">' + marks[cmd] + '</span><span>' +
            parseLatexSub(arg, false, depth + 1, checkLimit) + '</span></span>', false);
          continue;
        }

        if (cmd === 'left' || cmd === 'right') {
          skipW();
          if (p < len && text[p] === '.') { p++; continue; }
          if (p < len && text[p] === '\\') {
            p++;
            if (p < len && !/[a-zA-Z]/.test(text[p])) {
              const d = text[p++];
              out += escapeHtml(d === '|' ? '\u2016' : d);
            } else {
              const ds = p;
              while (p < len && /[a-zA-Z]/.test(text[p])) p++;
              const dn = text.slice(ds, p);
              out += escapeHtml(MATH_SYMBOLS[dn] || dn);
            }
          } else if (p < len) {
            out += escapeHtml(text[p++]);
          }
          continue;
        }

        if (cmd === 'displaystyle' || cmd === 'textstyle' || cmd === 'scriptstyle' || cmd === 'limits' || cmd === 'nolimits' ||
            cmd === 'big' || cmd === 'Big' || cmd === 'bigg' || cmd === 'Bigg' || cmd === 'bigl' || cmd === 'bigr' || cmd === 'Bigl' || cmd === 'Bigr') {
          continue;
        }

        if (MATH_BIGOPS[cmd]) {
          const sym = escapeHtml(MATH_BIGOPS[cmd]);
          const atom = (cmd === 'lim' || cmd === 'sup' || cmd === 'inf' || cmd === 'max' || cmd === 'min')
            ? '<span class="m-fn">' )FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW(+ sym + '</span>'
            : sym;
          out += attachScripts(atom, true);
          continue;
        }

        if (MATH_FUNCS.has(cmd)) {
          out += attachScripts('<span class="m-fn">' + escapeHtml(cmd) + '</span>', false);
          continue;
        }

        if (MATH_SYMBOLS[cmd]) {
          const sym = escapeHtml(MATH_SYMBOLS[cmd]);
          if (MATH_SPACED_OPS.has(cmd)) out += '<span class="m-op">' + sym + '</span>';
          else out += attachScripts(sym, false);
          continue;
        }

        out += attachScripts('<span class="m-fn">' + escapeHtml(cmd) + '</span>', false);
        continue;
      }

      if (ch === '+' || ch === '-' || ch === '=' || ch === '<' || ch === '>') {
        p++;
        const sym = ch === '-' ? '\u2212' : escapeHtml(ch);
        out += '<span class="m-op">' + sym + '</span>';
        continue;
      }

      if (ch === "'") {
        p++;
        out += '\u2032';
        continue;
      }

      if (/[a-zA-Z]/.test(ch)) {
        p++;
        out += attachScripts('<span class="m-var">' + ch + '</span>', false);
        continue;
      }

      if (/[0-9]/.test(ch)) {
        let j = p + 1;
        while (j < len && /[0-9.]/.test(text[j])) j++;
        const num = text.slice(p, j);
        p = j;
        out += attachScripts(escapeHtml(num), false);
        continue;
      }

      p++;
      out += attachScripts(escapeHtml(ch), false);
    }

    return out;
  }

  return parseLatexSub(src, !!isDisplay, 0, () => ++steps > MAX_STEPS);
}

function buildCodeCardHtml(codeText, langRaw) {
  const { label, family } = normalizeCodeLang(langRaw);
  const dotCls = family !== 'plain' ? (' lang-' + family) : '';
  const highlighted = highlightCodeHtml(codeText, langRaw);
  return '<div class="code-card">' +
    '<div class="code-head">' +
    '<span class="code-lang"><span class="code-lang-dot' + dotCls + '"></span>' + escapeHtml(label) + '</span>' +
    '<button type="button" class="code-copy">' + escapeHtml(i18n('code_copy')) + '</button>' +
    '</div>' +
    '<pre class="code-pre"><code>' + highlighted + '</code></pre>' +
    '</div>';
}

function renderInlineMarkdown(text) {
  const s = String(text || '');
  const n = s.length;
  let out = '';
  let i = 0;

  while (i < n) {
    const ch = s[i];

    // Escaped punctuation (\$ \* \\ etc.)
    if (ch === '\\' && i + 1 < n && /[\\`*_{}[\]()#+\-.!$~|]/.test(s[i + 1])) {
      // Check for \( ... \) inline math or \[ ... \] display math first!
      if (s[i + 1] === '(') {
        const end = s.indexOf('\\)', i + 2);
        if (end !== -1 && end > i + 2) {
          out += '<span class="math-inline">' + renderLatexMathHtml(s.slice(i + 2, end), false) + '</span>';
          i = end + 2;
          continue;
        }
      }
      if (s[i + 1] === '[') {
        const end = s.indexOf('\\]', i + 2);
        if (end !== -1 && end > i + 2) {
          out += '<span class="math-block">' + renderLatexMathHtml(s.slice(i + 2, end), true) + '</span>';
          i = end + 2;
          continue;
        }
      }
      out += escapeHtml(s[i + 1]);
      i += 2;
      continue;
    }

    // Inline code (`...` or ``...``)
    if (ch === '`') {
      let ticks = 1;
      while (i + ticks < n && s[i + ticks] === '`') ticks++;
      const delim = s.slice(i, i + ticks);
      const end = s.indexOf(delim, i + ticks);
      if (end !== -1) {
        const code = s.slice(i + ticks, end).trim();
        out += '<code class="md-code-inline">' + escapeHtml(code) + '</code>';
        i = end + ticks;
        continue;
      }
    }

    // Inline embedded display math $$...$$
    if (ch === '$' && s[i + 1] === '$') {
      const end = s.indexOf('$$', i + 2);
      if (end !== -1 && end > i + 2) {
        out += '<span class="math-block">' + renderLatexMathHtml(s.slice(i + 2, end), true) + '</span>';
        i = end + 2;
        continue;
      }
    }

    // Inline math $...$ (strict currency-safe delimiter rules)
    if (ch === '$' && i + 1 < n && s[i + 1] !== '$' && !/\s/.test(s[i + 1])) {
      let j = i + 1;
      let found = -1;
      while (j < n) {
        if (s[j] === '\\' && j + 1 < n) { j += 2; continue; }
        if (s[j] === '\n') break;
        if (s[j] === '$' && s[j - 1] !== ' ' && s[j - 1] !== '\t' && s[j + 1] !== '$' && !/[0-9]/.test(s[j + 1] || '')) {
          found = j;
          break;
        }
        j++;
      }
      if (found !== -1 && found > i + 1) {
        out += '<span class="math-inline">' + renderLatexMathHtml(s.slice(i + 1, found), false) + '</span>';
        i = found + 1;
        continue;
      }
    }

    // Safe Markdown link [label](https://...) with balanced parentheses support
    if (ch === '[') {
      const closeBr = s.indexOf(']', i + 1);
      if (closeBr !== -1 && s[closeBr + 1] === '(') {
        let depth = 1;
        let closePar = -1;
        for (let p = closeBr + 2; p < n; p++) {
          if (s[p] === '(') depth++;
          else if (s[p] === ')') {
            depth--;
            if (depth === 0) { closePar = p; break; }
          }
        }
        if (closePar !== -1) {
          const lbl = s.slice(i + 1, closeBr);
          const href = s.slice(closeBr + 2, closePar).trim();
          if (/^https?:\/\/[^\s<>"]+$/i.test(href)) {
            out += '<a class="md-link" href="' + escapeHtml(href) + '" target="_blank" rel="noopener noreferrer">' +
              renderInlineMarkdown(lbl) + '</a>';
            i = closePar + 1;
            continue;
          }
        }
      }
    }

    // Bold **...**
    if (ch === '*' && s[i + 1] === '*' && i + 2 < n && !/\s/.test(s[i + 2])) {
      const end = s.indexOf('**', i + 2);
      if (end !== -1 && end > i + 2 && !/\s/.test(s[end - 1])) {
        out += '<strong>' + renderInlineMarkdown(s.slice(i + 2, end)) + '</strong>';
        i = end + 2;
        continue;
      }
    }

    // Strikethrough ~~...~~
    if (ch === '~' && s[i + 1] === '~' && i + 2 < n && !/\s/.test(s[i + 2])) {
      const end = s.indexOf('~~', i + 2);
      if (end !== -1 && end > i + 2) {
        out += '<del>' + renderInlineMarkdown(s.slice(i + 2, end)) + '</del>';
        i = end + 2;
        continue;
      }
    }

    // Italic *...*
    if (ch === '*' && s[i + 1] !== '*' && i + 1 < n && !/\s/.test(s[i + 1])) {
      let j = i + 1;
      let end = -1;
      while (j < n) {
        if (s[j] === '\\' && j + 1 < n) { j += 2; continue; }
        if (s[j] === '*' && s[j + 1] !== '*' && s[j - 1] !== '*' && !/\s/.test(s[j - 1])) {
          end = j;
          break;
        }
        j++;
      }
      if (end !== -1 && end > i + 1) {
        out += '<em>' + renderInlineMarkdown(s.slice(i + 1, end)) + '</em>';
        i = end + 1;
        continue;
      }
    }

    out += escapeHtml(ch);
    i++;
  }
  return out;
}

function renderMarkdownToHtml(rawText, depth = 0) {
  const MAX_QUOTE_DEPTH = 8;
  const lines = String(rawText || '').replace(/\r\n/g, '\n').replace(/\r/g, '\n').split('\n');
  const total = lines.length;
  const blocks = [];
  let i = 0;

  const isTableSep = (ln) => /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$/.test(ln || '');
  const splitTableCells = (ln) => {
    let t = (ln || '').trim();
    if (t.startsWith('|')) t = t.slice(1);
    if (t.endsWith('|')) t = t.slice(0, -1);
    return t.split('|').map(c => c.trim());
  };

  // True only when a line starts a standalone display math block (multi-line opener or closed cleanly at EOL)
  const isBlockMathOpener = (ln, openTok, closeTok) => {
    const tr = (ln || '').trim();
    if (!tr.startsWith(openTok)) return false;
    const rest = tr.slice(openTok.length);
    const sameClose = rest.lastIndexOf(closeTok);
    return sameClose === -1 || rest.slice(sameClose + closeTok.length).trim() === '';
  };

  const isSpecialStart = (idx) => {
    const ln = lines[idx];
    if (ln === undefined) return true;
    const tr = ln.trim();
    if (!tr) return true;
    if (/^\s{0,3}(`{3,}|~{3,})/.test(ln)) return true;
    if (isBlockMathOpener(ln, '$$', '$$') || isBlockMathOpener(ln, '\\[', '\\]')) return true;
    if (/^#{1,4}\s+/.test(tr)) return true;
    if (/^(\*{3,}|-{3,}|_{3,})\s*$/.test(tr)) return true;
    if (depth < MAX_QUOTE_DEPTH && /^\s*>\s?/.test(ln)) return true;
    if (/^\s*[-*+]\s+/.test(ln) || /^\s*\d+\.\s+/.test(ln)) return true;
    if (ln.includes('|') && idx + 1 < total && isTableSep(lines[idx + 1])) return true;
    return false;
  };

  while (i < total) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) { i++; continue; }

    // 1. Fenced code block (```lang or ~~~lang, supports streaming unclosed fence!)
    const fenceMatch = line.match(/^\s{0,3}(`{3,}|~{3,})\s*([^\s`~]*)/);
    if (fenceMatch) {
      const fenceChar = fenceMatch[1][0];
      const fenceLen = fenceMatch[1].length;
      const lang = fenceMatch[2] || '';
      const closeRe = new RegExp('^\\s{0,3}' + fenceChar + '{' + fenceLen + ',}\\s*$');
      const codeLines = [];
      i++;
      while (i < total && !closeRe.test(lines[i])) {
        codeLines.push(lines[i]);
        i++;
      }
      if (i < total) i++;
      blocks.push(buildCodeCardHtml(codeLines.join('\n'), lang));
      continue;
    }

    // 2. Display math block: $$...$$ (standalone line or multi-line; lines with trailing prose fall through to inline)
    if (isBlockMathOpener(line, '$$', '$$')) {
      const rest = trimmed.slice(2);
      const sameLineClose = rest.lastIndexOf('$$');
      if (sameLineClose !== -1) {
        blocks.push('<div class="math-block">' + renderLatexMathHtml(rest.slice(0, sameLineClose), true) + '</div>');
        i++;
        continue;
      }
      const mathLines = [];
      let trailingAfter = '';
      if (rest.trim()) mathLines.push(rest);
      i++;
      while (i < total) {
        const cur = lines[i];
        const endIdx = cur.indexOf('$$');
        if (endIdx !== -1) {
          const before = cur.slice(0, endIdx).trim();
          if (before) mathLines.push(before);
          trailingAfter = cur.slice(endIdx + 2).trim();
          i++;
          break;
        }
        mathLines.push(cur);
        i++;
      }
      blocks.push('<div class="math-block">' + renderLatexMathHtml(mathLines.join('\n'), true) + '</div>');
      if (trailingAfter) blocks.push('<p class="md-p">' + renderInlineMarkdown(trailingAfter) + '</p>');
      continue;
    }

    // 3. Display math block: \[...\] (standalone line or multi-line; lines with trailing prose fall through to inline)
    if (isBlockMathOpener(line, '\\[', '\\]')) {
      const rest = trimmed.slice(2);
      const sameLineClose = rest.lastIndexOf('\\]');
      if (sameLineClose !== -1) {
        blocks.push('<div class="math-block">' + renderLatexMathHtml(rest.slice(0, sameLineClose), true) + '</div>');
        i++;
        continue;
      }
      const mathLines = [];
      let trailingAfter = '';
      if (rest.trim()) mathLines.push(rest);
      i++;
      while (i < total) {
        const cur = lines[i];
        const endIdx = cur.indexOf('\\]');
        if (endIdx !== -1) {
          const before = cur.slice(0, endIdx).trim();
          if (before) mathLines.push(before);
          trailingAfter = cur.slice(endIdx + 2).trim();
          i++;
          break;
        }
        mathLines.push(cur);
        i++;
      }
      blocks.push('<div class="math-block">' + renderLatexMathHtml(mathLines.join('\n'), true) + '</div>');
      if (trailingAfter) blocks.push('<p class="md-p">' + renderInlineMarkdown(trailingAfter) + '</p>');
      continue;
    }

    // 4. Headings (# .. ####)
    const hMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
    if (hMatch) {
      const lvl = hMatch[1].length;
      blocks.push('<h' + lvl + ' class="md-h' + lvl + '">' + renderInlineMarkdown(hMatch[2]) + '</h' + lvl + '>');
      i++;
      continue;
    }

    // 5. Horizontal rule
    if (/^(\*{3,}|-{3,}|_{3,})\s*$/.test(trimmed)) {
      blocks.push('<hr class="md-hr" />');
      i++;
      conti)FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW(nue;
    }

    // 6. Blockquote (recursion capped at MAX_QUOTE_DEPTH)
    if (depth < MAX_QUOTE_DEPTH && /^\s*>\s?/.test(line)) {
      const qLines = [];
      while (i < total && /^\s*>\s?/.test(lines[i])) {
        qLines.push(lines[i].replace(/^\s*>\s?/, ''));
        i++;
      }
      blocks.push('<blockquote class="md-quote">' + renderMarkdownToHtml(qLines.join('\n'), depth + 1) + '</blockquote>');
      continue;
    }

    // 7. GFM Table
    if (line.includes('|') && i + 1 < total && isTableSep(lines[i + 1])) {
      const headers = splitTableCells(line);
      i += 2;
      const bodyRows = [];
      while (i < total && lines[i].trim() && lines[i].includes('|')) {
        bodyRows.push(splitTableCells(lines[i]));
        i++;
      }
      let tbl = '<div class="md-table-wrap"><table class="md-table"><thead><tr>' +
        headers.map(h => '<th>' + renderInlineMarkdown(h) + '</th>').join('') +
        '</tr></thead><tbody>';
      bodyRows.forEach(row => {
        tbl += '<tr>' + headers.map((_, ci) => '<td>' + renderInlineMarkdown(row[ci] || '') + '</td>').join('') + '</tr>';
      });
      tbl += '</tbody></table></div>';
      blocks.push(tbl);
      continue;
    }

    // 8. Unordered list
    if (/^\s*[-*+]\s+/.test(line)) {
      const items = [];
      while (i < total && /^\s*[-*+]\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*[-*+]\s+/, ''));
        i++;
      }
      blocks.push('<ul class="md-ul">' + items.map(it => '<li>' + renderInlineMarkdown(it) + '</li>').join('') + '</ul>');
      continue;
    }

    // 9. Ordered list
    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (i < total && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*\d+\.\s+/, ''));
        i++;
      }
      blocks.push('<ol class="md-ol">' + items.map(it => '<li>' + renderInlineMarkdown(it) + '</li>').join('') + '</ol>');
      continue;
    }

    // 10. Normal paragraph
    const pLines = [line];
    i++;
    while (i < total && !isSpecialStart(i)) {
      pLines.push(lines[i]);
      i++;
    }
    blocks.push('<p class="md-p">' + pLines.map(renderInlineMarkdown).join('<br>') + '</p>');
  }

  return blocks.join('');
}

const botBubbleRafs = new WeakMap();

function cancelBotBubbleRender(el) {
  if (!el) return;
  const rafId = botBubbleRafs.get(el);
  if (rafId) {
    cancelAnimationFrame(rafId);
    botBubbleRafs.delete(el);
  }
}

function setBotBubbleContent(el, rawText, isStreaming = false) {
  if (!el) return;
  const txt = String(rawText || '');
  el.dataset.rawText = txt;
  el.classList.add('md-rich');

  const commit = () => {
    botBubbleRafs.delete(el);
    if (!el.classList.contains('bubble-bot')) return;
    el.innerHTML = renderMarkdownToHtml(el.dataset.rawText || '');
    if (isStreaming && el.isConnected) {
      const stream = document.getElementById('stream');
      if (stream) stream.scrollTop = stream.scrollHeight;
    }
  };

  if (!isStreaming) {
    cancelBotBubbleRender(el);
    commit();
    return;
  }

  if (!botBubbleRafs.has(el)) {
    botBubbleRafs.set(el, requestAnimationFrame(commit));
  }
}

function appendBotBubbleChunk(el, chunk) {
  if (!el) return '';
  const nextRaw = (el.dataset.rawText !== undefined ? el.dataset.rawText : (el.textContent || '')) + String(chunk || '');
  setBotBubbleContent(el, nextRaw, true);
  return nextRaw;
}

function flushBotBubbleRender(el) {
  if (!el || el.dataset.rawText === undefined) return;
  setBotBubbleContent(el, el.dataset.rawText, false);
}

function copyTextFallback(text) {
  try {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.setAttribute('readonly', '');
    ta.style.cssText = 'position:fixed;top:-9999px;left:-9999px;opacity:0';
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand('copy');
    ta.remove();
    return !!ok;
  } catch (e) {
    return false;
  }
}


function safeOutputUrl(rawPath) {
  if (typeof rawPath !== 'string' || !rawPath.startsWith('/v1/outputs/')) return null;
  if (rawPath.includes('..') || rawPath.includes('\\')) return null;
  return API_BASE + rawPath;
}

async function downloadPng(fullUrl, filename) {
  try {
    const res = await fetch(fullUrl);
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const blob = await res.blob();
    const objUrl = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = objUrl;
    a.download = filename || 'felsic-image.png';
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(objUrl), 5000);
  } catch (e) {
    window.open(fullUrl, '_blank', 'noopener');
  }
}

function newSession() {
  abortActiveMiniCpmTurn();
  activeSessionId = null;
  document.getElementById('stream').innerHTML = '';
  document.getElementById('stream').classList.add('hidden');
  document.getElementById('hero').classList.remove('hidden');
  document.getElementById('hintLine').classList.remove('hidden');
  document.getElementById('centerStage').classList.remove('has-messages');
  document.getElementById('topTitle').textContent = i18n('top_new');
  document.getElementById('promptInput').value = '';
  renderHistory();
  showView('home');
}

let activeJobTimers = new Map();

function renderMediaResultCard(card, fullUrl, isVideo, mdl, elapsedMs, gpuIndex) {
  const expert = document.body.classList.contains('expert');
  const elapsed = Number(elapsedMs);
  const timeStr = (Number.isFinite(elapsed) && elapsed > 0) ? `${(elapsed / 1000).toFixed(1)}s` : '';
  const mLabel = isVideo ? 'H3 Video' : (mdl === 'h3-image' ? 'H3 Image' : 'Klein 9B');
  const label = expert
    ? (timeStr ? `${mLabel} · GPU ${gpuIndex} · ${timeStr}` : `${mLabel} · GPU ${gpuIndex}`)
    : (timeStr ? `${i18n('done_in')} ${timeStr}` : i18n('done_lbl'));
  card.innerHTML = '';
  if (isVideo) {
    const vid = document.createElement('video');
    vid.controls = true;
    vid.autoplay = true;
    vid.loop = true;
    vid.muted = true;
    vid.playsInline = true;
    vid.style.cssText = 'width:100%;max-height:512px;display:block;border-radius:10px';
    card.appendChild(vid);
    applyMediaSrc(vid, `${fullUrl}?t=${Date.now()}`);
  } else {
    const img = document.createElement('img');
    img.alt = 'Generated image';
    card.appendChild(img);
    applyMediaSrc(img, `${fullUrl}?t=${Date.now()}`);
  }
  const metaRow = document.createElement('div');
  metaRow.className = 'media-meta';
  const span = document.createElement('span');
  span.textContent = label;
  const dl = document.createElement('a');
  dl.href = fullUrl;
  dl.download = isVideo ? 'felsic-video.mp4' : 'felsic-image.png';
  dl.style.cssText = 'color:var(--cyan);text-decoration:none';
  dl.textContent = isVideo ? i18n('save_mp4') : i18n('save_png');
  dl.addEventListener('click', ev => { ev.preventDefault(); downloadPng(fullUrl, isVideo ? 'felsic-video.mp4' : 'felsic-image.png'); });
  metaRow.appendChild(span);
  metaRow.appendChild(dl);
  card.appendChild(metaRow);
}

function formatJobProgress(msg, isVideo) {
  const m = typeof msg === 'string' ? msg : '';
  if (m === 'encoding_prompt') return { label: i18n('prog_encoding'), pct: 10 };
  const sm = m.match(/^step_(\d+)_of_(\d+)$/);
  if (sm) {
    const cur = parseInt(sm[1], 10);
    const tot = Math.max(1, parseInt(sm[2], 10));
    const span = isVideo ? 65 : 70;
    const pct = Math.min(82, Math.round(15 + ((cur - 1) / tot) * span));
    return { label: `${i18n('prog_step')} ${cur}/${tot}…`, pct };
  }
  if (m === 'decoding_image') return { label: i18n('prog_decoding_img'), pct: 88 };
  if (m === 'decoding_video') return { label: i18n('prog_decoding_vid'), pct: 82 };
  if (m === 'decoding_audio') return { label: i18n('prog_decoding_aud'), pct: 92 };
  if (m === 'muxing_video') return { label: i18n('prog_muxing'), pct: 97 };
  if (m.startsWith('generating_')) return { label: i18n('prog_queued'), pct: 6 };
  return { label: i18n(isVideo ? 'creating_vid' : 'creating_img'), pct: 4 };
}

function buildLoadingCardHtml(label, pct) {
  const safePct = Math.max(2, Math.min(100, Number(pct) || 4));
  return `<div class="media-loading" role="status" aria-live="polite">
    <div class="media-progress-row">
      <span class="media-progress-label">${escapeHtml(label)}</span>
      <span class="media-progress-pct">${safePct}%</span>
    </div>
    <div class="media-progress-track"><div class="media-progress-fill" style="width:${safePct}%"></div></div>
  </div>`;
}

function updateLoadingCard(card, msg, isVideo) {
  if (!card || !card.isConnected) return;
  const info = formatJobProgress(msg, isVideo);
  const lbl = card.querySelector('.media-progress-label');
  const pctEl = card.querySelector('.media-progress-pct');
  const fill = card.querySelector('.media-progress-fill');
  if (lbl && pctEl && fill) {
    lbl.textContent = info.label;
    pctEl.textContent = `${info.pct}%`;
    fill.style.width = `${info.pct}%`;
  } else {
    card.innerHTML = buildLoadingCardHtml(info.label, info.pct);
  }
}

function pollMediaJob(session, record, card, isVideo, mdl) {
  const jobId = record.job_id;
  if (!jobId) return;
  if (activeJobTimers.has(jobId)) {
    clearInterval(activeJobTimers.get(jobId));
    activeJobTimers.delete(jobId);
  }
  const stream = document.getElementById('stream');
  let pollFailures = 0;
  const maxPollFailures = 10;
  const intervalMs = isVideo ? 700 : 450;
  const timer = setInterval(async () => {
    try {
      const jr = await fetch(API_BASE + '/v1/jobs/' + encodeURIComponent(jobId));
      if (!jr.ok) throw new Error('HTTP ' + jr.status);
      const j = await jr.json();
      pollFailures = 0;
      if (j.status === 'queued' || j.status === 'running') {
        updateLoadingCard(card, j.message, isVideo);
      } else if (j.status === 'completed') {
        clearInterval(timer);
        if (activeJobTimers.get(jobId) === timer) activeJobTimers.delete(jobId);
        record.output_url = j.output_url;
        record.elapsed_ms = j.elapsed_ms;
        record.gpu_index = j.gpu_index;
        saveSessions();
        const fullUrl = safeOutputUrl(j.output_url);
        if (card.isConnected) {
          if (fullUrl) {
            renderMediaResultCard(card, fullUrl, isVideo, mdl, j.elapsed_ms, j.gpu_index);
          } else {
            const errEl = document.createElement('div');
            errEl.className = 'bubble-err';
            errEl.textContent = 'Invalid output path returned by daemon.';
            card.replaceWith(errEl);
          }
          if (stream) stream.scrollTop = stream.scrollHeight;
        }
        refreshGpus();
      } else if (j.status === 'failed' || j.status === 'rejected') {
        clearInterval(timer);
        if (activeJobTimers.get(jobId) === timer) activeJobTimers.delete(jobId);
        record.error = j.message || (isVideo ? 'Video generation failed.' : 'Generation failed.');
        saveSessions();
        if (card.isConnected) {
          const errEl = document.createElement('div');
          errEl.className = 'bubble-err';
          errEl.textContent = record.error;
          card.replaceWith(errEl);
        }
        refreshGpus();
      }
    } catch (e) {
      pollFailures += 1;
      if (pollFailures >= maxPollFailures) {
        clearInterval(timer);
        if (activeJobTimers.get(jobId) === timer) activeJobTimers.delete(jobId);
        record.error = isVideo
          ? 'Lost connection to local engine while rendering video.'
          : 'Lost connection to local engine while rendering.';
        saveSessions();
        if (card.isConnected) {
          const errEl = document.createElement('div');
          errEl.className = 'bubble-err';
          errEl.textContent = record.error;
          card.replaceWith(errEl);
        }
      }
    }
  }, intervalMs);
  activeJobTimers.set(jobId, timer);
}

function openSession(id) {
  const s = sessions.find(x => x.id === id);
  if (!s) return;
  abortActiveMiniCpmTurn();
)FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW(  activeSessionId = id;
  const stream = document.getElementById('stream');
  stream.innerHTML = '';
  document.getElementById('hero').classList.add('hidden');
  document.getElementById('hintLine').classList.add('hidden');
  stream.classList.remove('hidden');
  document.getElementById('centerStage').classList.add('has-messages');
  document.getElementById('topTitle').textContent = s.title;

  (s.turns || []).forEach(t => {
    if (!t || typeof t !== 'object') return;
    const el = document.createElement('div');
    el.className = 'turn';
    const u = document.createElement('div');
    u.className = 'bubble-user';
    if (typeof t.image_preview === 'string' && t.image_preview.startsWith('data:image/')) {
      const thumb = document.createElement('img');
      thumb.className = 'bubble-img';
      thumb.src = t.image_preview;
      thumb.alt = 'Attached photo';
      u.appendChild(thumb);
    }
    const txtSpan = document.createElement('div');
    txtSpan.textContent = typeof t.prompt === 'string' ? t.prompt : '';
    u.appendChild(txtSpan);
    el.appendChild(u);

    let rendered = false;
    if (t.kind === 'image' && t.output_url) {
      const fullUrl = safeOutputUrl(t.output_url);
      if (fullUrl) {
        const card = document.createElement('div');
        card.className = 'media-card';
        const img = document.createElement('img');
        img.alt = 'Generated image';
        const metaRow = document.createElement('div');
        metaRow.className = 'media-meta';
        const labelSpan = document.createElement('span');
        const elapsed = Number(t.elapsed_ms);
        const mLabel = t.model === 'h3-image' ? 'H3 Image' : 'Klein 9B';
        labelSpan.textContent = (Number.isFinite(elapsed) && elapsed > 0)
          ? `${mLabel} · ${(elapsed / 1000).toFixed(1)}s`
          : mLabel;
        const dl = document.createElement('a');
        dl.href = fullUrl;
        dl.download = 'felsic-image.png';
        dl.style.cssText = 'color:var(--cyan);text-decoration:none';
        dl.textContent = i18n('save_png');
        dl.addEventListener('click', ev => { ev.preventDefault(); downloadPng(fullUrl, 'felsic-image.png'); });
        metaRow.appendChild(labelSpan);
        metaRow.appendChild(dl);
        card.appendChild(img);
        card.appendChild(metaRow);
        el.appendChild(card);
        applyMediaSrc(img, fullUrl);
        rendered = true;
      }
    } else if (t.kind === 'video' && t.output_url) {
      const fullUrl = safeOutputUrl(t.output_url);
      if (fullUrl) {
        const card = document.createElement('div');
        card.className = 'media-card';
        const vid = document.createElement('video');
        vid.controls = true;
        vid.loop = true;
        vid.muted = true;
        vid.playsInline = true;
        vid.style.cssText = 'width:100%;max-height:512px;display:block;border-radius:10px';
        const metaRow = document.createElement('div');
        metaRow.className = 'media-meta';
        const labelSpan = document.createElement('span');
        const elapsed = Number(t.elapsed_ms);
        labelSpan.textContent = (Number.isFinite(elapsed) && elapsed > 0)
          ? `H3 Video · ${(elapsed / 1000).toFixed(1)}s`
          : 'H3 Video';
        const dl = document.createElement('a');
        dl.href = fullUrl;
        dl.download = 'felsic-video.mp4';
        dl.style.cssText = 'color:var(--cyan);text-decoration:none';
        dl.textContent = i18n('save_mp4');
        dl.addEventListener('click', ev => { ev.preventDefault(); downloadPng(fullUrl, 'felsic-video.mp4'); });
        metaRow.appendChild(labelSpan);
        metaRow.appendChild(dl);
        card.appendChild(vid);
        card.appendChild(metaRow);
        el.appendChild(card);
        applyMediaSrc(vid, fullUrl);
        rendered = true;
      }
    } else if (t.kind === 'chat' && t.reply) {
      if (!t.error && t.reasoning) {
        const box = document.createElement('details');
        box.className = 'think-box';
        const sum = document.createElement('summary');
        sum.textContent = i18n('reasoning_label');
        const bodyDiv = document.createElement('div');
        bodyDiv.className = 'think-body';
        bodyDiv.textContent = t.reasoning;
        box.appendChild(sum);
        box.appendChild(bodyDiv);
        el.appendChild(box);
      }
      const b = document.createElement('div');
      if (t.error) {
        b.className = 'bubble-err';
        b.textContent = t.reply;
      } else {
        b.className = 'bubble-bot';
        setBotBubbleContent(b, t.reply, false);
      }
      el.appendChild(b);
      rendered = true;
    }

    if (!rendered && (t.kind === 'image' || t.kind === 'video') && t.job_id && !t.output_url && !t.error) {
      const isVid = t.kind === 'video';
      const card = document.createElement('div');
      card.className = 'media-card';
      card.innerHTML = buildLoadingCardHtml(i18n(isVid ? 'creating_vid' : 'creating_img'), 4);
      el.appendChild(card);
      pollMediaJob(s, t, card, isVid, t.model || (isVid ? 'h3-video' : 'klein-9b'));
      rendered = true;
    }

    if (!rendered) {
      const b = document.createElement('div');
      b.className = 'bubble-err';
      b.textContent = t.error || (t.kind === 'image' ? 'Image unavailable or render interrupted.' : (t.kind === 'video' ? 'Video unavailable or render interrupted.' : 'No reply saved for this turn.'));
      el.appendChild(b);
    }
    stream.appendChild(el);
  });
  stream.scrollTop = stream.scrollHeight;
  renderHistory();
  showView('home');
}

function getOrCreateSession(firstPrompt) {
  let s = sessions.find(x => x.id === activeSessionId);
  if (!s) {
    const shortTitle = firstPrompt.slice(0, 32) + (firstPrompt.length > 32 ? '…' : '');
    s = { id: 's_' + Date.now(), title: shortTitle, turns: [] };
    sessions.unshift(s);
    activeSessionId = s.id;
    document.getElementById('topTitle').textContent = shortTitle;
  }
  return s;
}

function toggleAdv() {
  const d = document.getElementById('advDrawer');
  const b = document.getElementById('advBtn');
  d.classList.toggle('hidden');
  b.classList.toggle('open', !d.classList.contains('hidden'));
}

function applyPreset() {
  const [w, h] = document.getElementById('presetSelect').value.split('x');
  document.getElementById('optW').value = w;
  document.getElementById('optH').value = h;
}

function shortModelName(id) {
  if (!id || typeof id !== 'string') return '';
  const parts = id.split(/[\\/]/);
  return parts[parts.length - 1] || id;
}

function selectedChatEndpoint() {
  const sel = document.getElementById('chatEndpointSelect');
  const id = sel ? sel.value : '';
  if (id) {
    const found = endpointsCache.find(e => e.id === id);
    if (found) return found;
  }
  return endpointsCache.find(e => e.role === 'primary') || endpointsCache[0] || null;
}

function updateModelSub() {
  const expert = document.body.classList.contains('expert');
  if (taskMode === 'image') {
    document.getElementById('modelSub').textContent = expert
      ? (selectedImageModel === 'h3-image' ? 'H3 Image UD-Q2_K_XL · Media GPU' : 'Flux.2 Q4_0 · Media GPU')
      : i18n('sub_image');
  } else if (taskMode === 'video') {
    document.getElementById('modelSub').textContent = expert
      ? 'H3 FL2VA Q4_K_M · Media GPU'
      : i18n('sub_video');
  } else if (chatVoice.active) {
    const eng = document.getElementById('cvEngineSel');
    const isWs = eng && eng.value !== 'local';
    document.getElementById('modelSub').textContent = isWs ? i18n('sub_duplex_ws') : i18n('sub_duplex_local');
  } else if (isMiniCpmSelected()) {
    const u = getMiniCpmWsUrl();
    document.getElementById('modelSub').textContent = expert
      ? `${u} · Omni Full-Duplex`
      : i18n('sub_minicpm_ready');
  } else if (modelState.agnes && !modelState.strata) {
    document.getElementById('modelSub').textContent = expert
      ? 'Agnes 3.1 Flash · Felsic native'
      : 'Agnes 3.1 Flash · Felsic';
  } else {
    const ep = selectedChatEndpoint();
    if (ep) {
      const ok = ep.id === 'strata-local' ? (modelState.agnes || modelState.strata || !!ep.online) : !!ep.online;
      document.getElementById('modelSub').textContent = expert
        ? `${ep.url} · ${ep.role}`
        : (ok ? i18n('sub_chat_ready') : i18n('sub_chat_off'));
    } else {
      document.getElementById('modelSub').textContent = expert
        ? 'Strata HTTP bridge · LLM GPU'
        : ((modelState.agnes || modelState.strata) ? i18n('sub_chat_ready') : i18n('sub_chat_off'));
    }
  }
}

function showCvPopStatus(msg, isErr = false) {
  const el = document.getElementById('cvPopStatus');
  if (!el) return;
  if (cvPopStatusTimer) { clearTimeout(cvPopStatusTimer); cvPopStatusTimer = null; }
  if (!msg) {
    el.textContent = '';
    el.className = 'cv-pop-status hidden';
    return;
  }
  el.textContent = msg;
  el.className = 'cv-pop-status' + (isErr ? ' err' : '');
  if (!isErr) {
    cvPopStatusTimer = setTimeout(() => {
      el.classList.add('hidden');
      cvPopStatusTimer = null;
    }, 3500);
  }
}

function showCvNotice(msg) {
  const box = document.getElementById('cvNotice');
  const txt = document.getElementById('cvNoticeText');
  if (!box || !txt) return;
  if (!msg) {
    box.classList.add('hidden');
    txt.textContent = '';
    return;
  }
  txt.textContent = msg;
  box.classList.remove('hidden');
}

function clearCvNotice() {
  showCvNotice('');
}

function positionCvPopover() {
  const drawer = document.getElementById('cvDrawer');
  if (!drawer || !cvPopoverOpen) return;
  const trigger = document.getElementById(chatVoice.active ? 'cvCfgBtn' : 'liveCfgBtn');
  const anchor = document.querySelector('.composer-anchor') || trigger;
  if (!trigger || !anchor) return;

  const tRect = trigger.getBoundingClientRect();
  const aRect = anchor.getBoundingClientRect();
  const topbar = document.querySelector('header.topbar');
  const topLimit = (topbar ? topbar.getBoundingClientRect().bottom : 54) + 8;
  const vw = window.innerWidth || document.documentElement.clientWidth || 1280;
  const vh = window.innerHeight || document.documentElement.clientHeight || 820;

  const popW = Math.min(390, Math.max(260, vw - 24));
  const rightPx = Math.max(12, Math.min(vw - popW - 12, Math.round(vw - aRect.right)));
  drawer.style.width = popW + 'px';
  drawer.style.right = rightPx + 'px';
  drawer.style.left = 'auto';

  const availAbove = Math.floor(tRect.top - 10 - topLimit);
  const availBelow = Math.floor(vh - tRect.bottom - 12);
  if (availAbove >= 280 || (availAbove >= 200 && availAbove >= availBelow)) {
    const bottomPx = Math.max(12, Math.round(vh - tRect.top + 10));
    drawer.style.top = 'auto';
    drawer.style.bottom = bottomPx + 'px';
    drawer.style.maxHeight = Math.min(540, Math.max(140, Math.floor(vh - bottomPx - topLimit))) + 'px';
  } else if (availBelow >= 220) {
    const topPx = Math.max(Math.round(topLimit), Math.round(tRect.bottom + 10));
    drawer.style.bottom = 'auto';
    drawer.style.top = topPx + 'px';
    drawer.style.maxHeight = Math.min(540, Math.max(140, Math.floor(vh - topPx - 12))) + 'px';
  } else {
    drawer.style.bottom = 'auto';
    drawer.style.top = Math.round(topLimit) + 'px';
    drawer.style.maxHeight = Math.min(540, Math.max(180, Math.floor(vh - topLimit - 16))) + 'px';
  }
}

function setCvPopoverOpen(open, returnFocus = false) {
  cvPopoverOpen = !!open;
  if (cvPopoverOpen && cvQuickMode) setQuickPicker('');
  const drawer = document.getElementById('cvDrawer');
  if (drawer) drawer.classList.toggle('hidden', !cvPopoverOpen);
  ['liveCfgBtn', 'cvCfgBtn'].forEach(id => {
    const b = document.getElementById(id);
    if (b) {
      b.setAttribute('aria-expanded', cvPopoverOpen ? 'true' : 'false');
      b.classList.toggle('open', cvPopoverOpen);
    }
  });
  if (cvPopoverOpen) {
    positionCvPopover();
    refreshCvMediaDevices();
    const firstCtrl = drawer ? drawer.querySelector('select, input, button') : null;
    )FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW(if (firstCtrl) firstCtrl.focus();
  } else {
    showCvPopStatus('');
    if (returnFocus) {
      const target = document.getElementById(chatVoice.active ? 'cvCfgBtn' : 'liveCfgBtn');
      if (target) target.focus();
    }
  }
}

function positionQuickPicker() {
  const pop = document.getElementById('cvQuickPop');
  if (!pop || !cvQuickMode) return;
  const triggerId = cvQuickMode === 'cam' ? 'cvCamMenuBtn' : 'cvMicMenuBtn';
  const trigger = document.getElementById(triggerId);
  if (!trigger) return;
  const tRect = trigger.getBoundingClientRect();
  const topbar = document.querySelector('header.topbar');
  const topLimit = (topbar ? topbar.getBoundingClientRect().bottom : 54) + 8;
  const vw = window.innerWidth || document.documentElement.clientWidth || 1280;
  const vh = window.innerHeight || document.documentElement.clientHeight || 820;
  const popW = Math.min(356, Math.max(240, vw - 24));
  const leftPx = Math.max(12, Math.min(vw - popW - 12, Math.round(tRect.right - popW)));
  pop.style.width = popW + 'px';
  pop.style.left = leftPx + 'px';
  pop.style.right = 'auto';
  const availAbove = Math.floor(tRect.top - 10 - topLimit);
  const availBelow = Math.floor(vh - tRect.bottom - 12);
  if (availAbove >= 280 || (availAbove >= 200 && availAbove >= availBelow)) {
    const bottomPx = Math.max(12, Math.round(vh - tRect.top + 10));
    pop.style.top = 'auto';
    pop.style.bottom = bottomPx + 'px';
    pop.style.maxHeight = Math.min(460, Math.max(140, Math.floor(vh - bottomPx - topLimit))) + 'px';
  } else if (availBelow >= 220) {
    const topPx = Math.max(Math.round(topLimit), Math.round(tRect.bottom + 10));
    pop.style.bottom = 'auto';
    pop.style.top = topPx + 'px';
    pop.style.maxHeight = Math.min(460, Math.max(140, Math.floor(vh - topPx - 12))) + 'px';
  } else {
    pop.style.bottom = 'auto';
    pop.style.top = Math.round(topLimit) + 'px';
    pop.style.maxHeight = Math.min(460, Math.max(180, Math.floor(vh - topLimit - 16))) + 'px';
  }
}

function renderQuickPicker(restoreFocusKey = '') {
  const body = document.getElementById('cvQuickBody');
  const footWrap = document.getElementById('cvQuickFoot');
  const titleEl = document.getElementById('cvQuickTitle');
  const pop = document.getElementById('cvQuickPop');
  if (!body || !cvQuickMode) return;
  const activeKey = restoreFocusKey || (document.activeElement && pop && pop.contains(document.activeElement)
    ? (document.activeElement.dataset.focusKey || '')
    : '');
  body.innerHTML = '';
  if (footWrap) {
    footWrap.innerHTML = '';
    footWrap.classList.add('hidden');
  }

  const devs = Array.isArray(chatVoice.mediaDevices) ? chatVoice.mediaDevices : [];

  if (cvQuickMode === 'cam') {
    if (titleEl) titleEl.textContent = i18n('voice_camera');
    const cams = devs.filter(d => d.kind === 'videoinput' && d.deviceId);
    const camSel = document.getElementById('cvCamSel');
    const activeCamId = camSel ? camSel.value : '';

    const group = document.createElement('div');
    group.className = 'cv-quick-group';
    group.setAttribute('role', 'radiogroup');
    group.setAttribute('aria-label', i18n('voice_camera'));
    body.appendChild(group);

    const addCamRow = (id, label, canStar) => {
      const wrap = document.createElement('div');
      wrap.style.display = 'flex';
      wrap.style.alignItems = 'center';
      wrap.style.gap = '4px';

      const row = document.createElement('button');
      row.type = 'button';
      const isSelected = activeCamId === id;
      const isDef = canStar && !!id && chatVoice.defaultCam === id;
      row.className = 'cv-dev-row' + (isSelected ? ' selected' : '');
      row.dataset.focusKey = 'cam:' + id;
      row.setAttribute('role', 'radio');
      row.setAttribute('aria-checked', isSelected ? 'true' : 'false');

      const radio = document.createElement('span');
      radio.className = 'cv-dev-radio';
      const name = document.createElement('span');
      name.className = 'cv-dev-name';
      name.textContent = label;
      row.appendChild(radio);
      row.appendChild(name);
      if (isDef) {
        const badge = document.createElement('span');
        badge.className = 'cv-dev-badge';
        badge.textContent = i18n('voice_cam_default');
        row.appendChild(badge);
      }
      row.addEventListener('click', (ev) => {
        ev.stopPropagation();
        chatVoice.camExplicitDefault = (id === '');
        if (camSel) camSel.value = id;
        saveCvPrefs();
        setQuickPicker('', true);
        startWebcam();
      });
      wrap.appendChild(row);

      if (canStar && id) {
        const star = document.createElement('button');
        star.type = 'button';
        star.className = 'cv-star-btn' + (isDef ? ' is-def' : '');
        star.dataset.focusKey = 'star:' + id;
        star.innerHTML = isDef
          ? '<svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" aria-hidden="true"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"></polygon></svg>'
          : '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" aria-hidden="true"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"></polygon></svg>';
        star.setAttribute('aria-pressed', isDef ? 'true' : 'false');
        star.title = i18n('voice_cam_set_default') + ': ' + label;
        star.setAttribute('aria-label', i18n('voice_cam_set_default') + ': ' + label);
        star.addEventListener('click', (ev) => {
          ev.stopPropagation();
          chatVoice.defaultCam = (chatVoice.defaultCam === id) ? '' : id;
          if (chatVoice.defaultCam && !chatVoice.camActive && camSel) {
            chatVoice.camExplicitDefault = false;
            camSel.value = chatVoice.defaultCam;
          }
          saveCvPrefs();
          if (camSel) {
            Array.from(camSel.options).forEach(opt => {
              if (!opt.value) return;
              const base = opt.textContent.replace(/ \u2605$/, '');
              opt.textContent = (chatVoice.defaultCam && opt.value === chatVoice.defaultCam) ? (base + ' \u2605') : base;
            });
          }
          renderQuickPicker('star:' + id);
        });
        wrap.appendChild(star);
      }
      group.appendChild(wrap);
    };

    addCamRow('', i18n('voice_sys_cam'), false);
    const anyCamDetected = devs.some(d => d.kind === 'videoinput');
    if (cams.length === 0 && !anyCamDetected) {
      const empty = document.createElement('div');
      empty.className = 'cv-quick-empty';
      empty.textContent = i18n('voice_cam_none');
      body.appendChild(empty);
    } else if (cams.length > 0) {
      cams.forEach((d, idx) => {
        addCamRow(d.deviceId, d.label || (i18n('voice_camera') + ' ' + (idx + 1)), true);
      });
    }
    if (activeKey) {
      const el = Array.from(body.querySelectorAll('[data-focus-key]')).find(n => n.dataset.focusKey === activeKey);
      if (el) el.focus();
    }
    return;
  }

  // Audio quick picker (Microphone + Headset + 1-click Test)
  if (titleEl) titleEl.textContent = i18n('voice_audio_picker_title');
  const micSel = document.getElementById('cvMicSel');
  const spkSel = document.getElementById('cvSpkSel');
  const activeMic = micSel ? micSel.value : '';
  const activeSpk = spkSel ? spkSel.value : '';
  const mics = devs.filter(d => d.kind === 'audioinput' && d.deviceId);
  const spks = devs.filter(d => d.kind === 'audiooutput' && d.deviceId);

  const secM = document.createElement('div');
  secM.className = 'cv-quick-sec';
  secM.textContent = i18n('voice_mic');
  body.appendChild(secM);

  const micGroup = document.createElement('div');
  micGroup.className = 'cv-quick-group';
  micGroup.setAttribute('role', 'radiogroup');
  micGroup.setAttribute('aria-label', i18n('voice_mic'));
  body.appendChild(micGroup);

  const addAudioRow = (container, prefix, listVal, id, label, onPick) => {
    const row = document.createElement('button');
    row.type = 'button';
    const sel = listVal === id;
    row.className = 'cv-dev-row' + (sel ? ' selected' : '');
    row.dataset.focusKey = prefix + ':' + id;
    row.setAttribute('role', 'radio');
    row.setAttribute('aria-checked', sel ? 'true' : 'false');
    const radio = document.createElement('span');
    radio.className = 'cv-dev-radio';
    const name = document.createElement('span');
    name.className = 'cv-dev-name';
    name.textContent = label;
    row.appendChild(radio);
    row.appendChild(name);
    row.addEventListener('click', (ev) => {
      ev.stopPropagation();
      onPick(id, prefix + ':' + id);
    });
    container.appendChild(row);
  };

  addAudioRow(micGroup, 'mic', activeMic, '', i18n('voice_sys_mic'), (id, fk) => {
    if (micSel) micSel.value = id;
    saveCvPrefs();
    renderQuickPicker(fk);
    if (chatVoice.active) hotSwapMicStream();
  });
  mics.forEach((d, idx) => {
    addAudioRow(micGroup, 'mic', activeMic, d.deviceId, d.label || (i18n('voice_mic') + ' ' + (idx + 1)), (id, fk) => {
      if (micSel) micSel.value = id;
      saveCvPrefs();
      renderQuickPicker(fk);
      if (chatVoice.active) hotSwapMicStream();
    });
  });

  const secS = document.createElement('div');
  secS.className = 'cv-quick-sec';
  secS.textContent = i18n('voice_headset');
  body.appendChild(secS);

  const spkGroup = document.createElement('div');
  spkGroup.className = 'cv-quick-group';
  spkGroup.setAttribute('role', 'radiogroup');
  spkGroup.setAttribute('aria-label', i18n('voice_headset'));
  body.appendChild(spkGroup);

  addAudioRow(spkGroup, 'spk', activeSpk, '', i18n('voice_sys_headset'), (id, fk) => {
    if (spkSel) spkSel.value = id;
    onCvSpkChange();
    renderQuickPicker(fk);
  });
  spks.forEach((d, idx) => {
    addAudioRow(spkGroup, 'spk', activeSpk, d.deviceId, d.label || (i18n('voice_headset') + ' ' + (idx + 1)), (id, fk) => {
      if (spkSel) spkSel.value = id;
      onCvSpkChange();
      renderQuickPicker(fk);
    });
  });

  const footTarget = footWrap || body;
  if (footWrap) footWrap.classList.remove('hidden');
  if (chatVoice.quickStatusMsg) {
    const stEl = document.createElement('div');
    stEl.className = 'cv-quick-status' + (chatVoice.quickStatusErr ? ' err' : '');
    stEl.setAttribute('role', 'status');
    stEl.textContent = chatVoice.quickStatusMsg;
    footTarget.appendChild(stEl);
  }

  const foot = document.createElement('div');
  foot.className = 'cv-quick-foot';
  const testBtn = document.createElement('button');
  testBtn.type = 'button';
  testBtn.className = 'cv-btn';
  testBtn.dataset.focusKey = 'audio:test';
  testBtn.textContent = i18n('voice_test');
  testBtn.addEventListener('click', (ev) => {
    ev.stopPropagation();
    testCvHeadset();
  });
  foot.appendChild(testBtn);
  footTarget.appendChild(foot);

  if (activeKey && pop) {
    const el = Array.from(pop.querySelectorAll('[data-focus-key]')).find(n => n.dataset.focusKey === activeKey);
    if (el) el.focus();
  }
}

function setQuickPicker(mode, returnFocus = false) {
  const prev = cvQuickMode;
  cvQuickMode = (mode === 'cam' || mode === 'audio') ? mode : '';
  if (cvQuickMode && cvPopoverOpen) setCvPopoverOpen(false);
  if (!cvQuickMode) {
    chatVoice.quickStatusMsg = '';
    chatVoice.quickStatusErr = false;
  }
  const pop = document.getElementById('cvQuickPop');
  if (pop) pop.classList.toggle('hidden', !cvQuickMode);
  const micMenu = document.getElementById('cvMicMenuBtn');
  const camMenu = document.getElementById('cvCamMenuBtn');
  if (micMenu) {
    micMenu.setAttribute('aria-expanded', cvQuickMode === 'audio' ? 'true' : 'false');
    micMenu.classList.toggle('open', cvQuickMode === 'audio');
  }
  if (camMenu) {
    camMenu.setAttribute('aria-expanded', cvQuickMode === 'cam' ? 'true' : 'false');
    camMenu.classList.toggle('open', cvQu)FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW(ickMode === 'cam');
  }
  if (cvQuickMode) {
    renderQuickPicker();
    positionQuickPicker();
    refreshCvMediaDevices();
    const first = pop ? pop.querySelector('.cv-dev-row.selected, .cv-dev-row, button') : null;
    if (first) first.focus();
  } else if (returnFocus && prev) {
    const tgt = document.getElementById(prev === 'cam' ? 'cvCamMenuBtn' : 'cvMicMenuBtn');
    if (tgt) tgt.focus();
  }
}

function toggleQuickPicker(mode) {
  if (cvQuickMode === mode) setQuickPicker('');
  else setQuickPicker(mode);
}

function getLiveStatusText() {
  if (!chatVoice.ready) return i18n('voice_connecting');
  if (chatVoice.aiSpeaking) return i18n('voice_speaking');
  if (chatVoice.interruptedUntil > Date.now()) return i18n('voice_interrupted');
  if (chatVoice.micMuted) return i18n('voice_muted');
  if (chatVoice.screenActive && chatVoice.camActive) return i18n('voice_listening_screen_cam');
  if (chatVoice.screenActive) return i18n('voice_listening_screen');
  if (chatVoice.camActive) return i18n('voice_listening_cam');
  return i18n('voice_listening');
}

function syncLiveChrome(forceOverlay = true) {
  const live = chatVoice.active;
  const isChat = taskMode === 'chat';

  const voiceBar = document.getElementById('chatVoiceBar');
  if (voiceBar) {
    voiceBar.classList.toggle('hidden', !live);
    voiceBar.classList.toggle('live', live);
    voiceBar.classList.toggle('speaking', live && chatVoice.aiSpeaking);
    voiceBar.classList.toggle('muted', live && chatVoice.micMuted);
    voiceBar.classList.toggle('sharing', live && chatVoice.screenActive);
  }
  const compTop = document.getElementById('composerTop');
  if (compTop) compTop.classList.toggle('hidden', live);
  const splitBtn = document.getElementById('liveSplitBtn');
  if (splitBtn) {
    const expert = document.body.classList.contains('expert');
    const ep = selectedChatEndpoint();
    const duplexReady = !!(studioDuplexConfigured || getMiniCpmWsUrl());
    const chatReady = !!(duplexReady || modelState.agnes || modelState.strata || (ep && ep.online));
    const showLive = !live && (expert || chatReady);
    splitBtn.classList.toggle('hidden', !showLive);
  }

  const intBtn = document.getElementById('cvInterruptBtn');
  if (intBtn) {
    intBtn.classList.toggle('speaking', live && chatVoice.aiSpeaking);
    intBtn.classList.toggle('idle', !(live && chatVoice.aiSpeaking));
  }

  const micSplit = document.getElementById('cvMicSplit');
  const muteBtn = document.getElementById('cvMuteBtn');
  if (muteBtn) {
    const muted = chatVoice.micMuted;
    if (micSplit) micSplit.classList.toggle('muted-on', muted);
    muteBtn.setAttribute('aria-pressed', muted ? 'true' : 'false');
    const lbl = i18n(muted ? 'voice_unmute' : 'voice_mute');
    muteBtn.title = lbl;
    muteBtn.setAttribute('aria-label', lbl);
    const icoOn = muteBtn.querySelector('.ico-mic');
    const icoOff = muteBtn.querySelector('.ico-mic-off');
    if (icoOn) icoOn.classList.toggle('hidden', muted);
    if (icoOff) icoOff.classList.toggle('hidden', !muted);
  }

  const camSplit = document.getElementById('cvCamSplit');
  const camBtn = document.getElementById('cvCamBtn');
  if (camBtn) {
    if (camSplit) camSplit.classList.toggle('cam-on', chatVoice.camActive);
    camBtn.setAttribute('aria-pressed', chatVoice.camActive ? 'true' : 'false');
    const lbl = i18n(chatVoice.camActive ? 'voice_webcam_stop' : 'voice_webcam');
    camBtn.title = lbl;
    camBtn.setAttribute('aria-label', lbl);
    const icoOn = camBtn.querySelector('.ico-cam');
    const icoOff = camBtn.querySelector('.ico-cam-off');
    if (icoOn) icoOn.classList.toggle('hidden', !chatVoice.camActive);
    if (icoOff) icoOff.classList.toggle('hidden', chatVoice.camActive);
  }

  const screenBtn = document.getElementById('cvScreenBtn');
  if (screenBtn) {
    screenBtn.classList.toggle('screen-on', chatVoice.screenActive);
    screenBtn.setAttribute('aria-pressed', chatVoice.screenActive ? 'true' : 'false');
    const sLbl = i18n(chatVoice.screenActive ? 'voice_screen_stop' : 'voice_screen_share');
    screenBtn.title = sLbl;
    screenBtn.setAttribute('aria-label', sLbl);
  }

  const camPrevBtn = document.getElementById('cvCamPreviewBtn');
  if (camPrevBtn) {
    camPrevBtn.classList.toggle('cam-on', chatVoice.camActive);
    camPrevBtn.textContent = i18n(chatVoice.camActive ? 'voice_cam_hide' : 'voice_preview');
  }

  const hasVisual = chatVoice.camActive || chatVoice.screenActive;
  const camDock = document.getElementById('cvCamDock');
  const camFrame = camDock ? camDock.querySelector('.cv-cam-frame') : null;
  const scrVid = document.getElementById('cvScreenPreview');
  const camVid = document.getElementById('cvVideoPreview');
  if (camDock) {
    camDock.classList.toggle('hidden', !isChat || !hasVisual);
    camDock.classList.toggle('streaming', live && hasVisual);
  }
  if (camFrame) camFrame.classList.toggle('has-both', chatVoice.screenActive && chatVoice.camActive);
  if (scrVid) scrVid.classList.toggle('hidden', !chatVoice.screenActive);
  if (camVid) camVid.classList.toggle('hidden', !chatVoice.camActive);
  if (chatVoice.screenActive && chatVoice.camActive) setTxt('cvCamStatus', 'voice_screen_cam_badge');
  else if (chatVoice.screenActive) setTxt('cvCamStatus', 'voice_screen_badge');
  else setTxt('cvCamStatus', live && chatVoice.camActive ? 'voice_cam_live_badge' : 'voice_cam_badge');

  const attachBtn = document.getElementById('attachImgBtn');
  if (attachBtn) {
    const k = live ? 'attach_img_live' : 'attach_img';
    attachBtn.title = i18n(k);
    attachBtn.setAttribute('aria-label', i18n(k));
  }

  if (isChat) {
    document.getElementById('heroSub').textContent = live ? i18n('hero_chat_duplex') : i18n('hero_chat');
    document.getElementById('promptInput').placeholder = live ? i18n('ph_duplex') : i18n('ph_chat');
  }

  const stateLbl = document.getElementById('cvStateLabel');
  if (stateLbl && live) {
    stateLbl.textContent = getLiveStatusText();
  }
  updateModelSub();
  updateModelChip();
  if (cvPopoverOpen) positionCvPopover();
  if (cvQuickMode) positionQuickPicker();
  syncScreenOverlay(forceOverlay);
}

function applyImageModelDefaults() {
  const isH3 = selectedImageModel === 'h3-image';
  const optSteps = document.getElementById('optSteps');
  if (optSteps) optSteps.value = isH3 ? '6' : '4';
  const def = isH3 ? 1024 : 512;
  const presetSel = document.getElementById('presetSelect');
  const optW = document.getElementById('optW');
  const optH = document.getElementById('optH');
  if (presetSel) presetSel.value = def + 'x' + def;
  if (optW) optW.value = String(def);
  if (optH) optH.value = String(def);
}

function launchLiveOneClick() {
  clearCvNotice();
  setCvPopoverOpen(false);
  if (taskMode !== 'chat') setTaskMode('chat');
  startChatVoice();
}

function setTaskMode(m, opts = {}) {
  const applyDefaults = typeof opts === 'boolean' ? opts : (opts.applyDefaults !== false);
  const keepPopover = typeof opts === 'object' && !!opts.keepPopover;
  const isImg = m === 'image';
  const isVid = m === 'video';
  const isChat = !isImg && !isVid;
  taskMode = isImg ? 'image' : (isVid ? 'video' : 'chat');
  document.getElementById('pillImage').className = 'chip ' + (isImg ? 'img-active' : '');
  const pv = document.getElementById('pillVideo');
  if (pv) pv.className = 'chip ' + (isVid ? 'img-active' : '');
  document.getElementById('pillChat').className = 'chip ' + (isChat ? 'chat-active' : '');
  document.getElementById('presetSelect').classList.toggle('hidden', isChat);
  const imSw = document.getElementById('imageModelSwitch');
  const mTitle = document.getElementById('modelTitle');
  if (applyDefaults) {
    if (isImg) {
      applyImageModelDefaults();
    } else if (isVid) {
      const optSteps = document.getElementById('optSteps');
      const presetSel = document.getElementById('presetSelect');
      const optW = document.getElementById('optW');
      const optH = document.getElementById('optH');
      if (optSteps) optSteps.value = '8';
      if (presetSel && presetSel.value === '1024x1024') presetSel.value = '512x512';
      if (optW && optW.value === '1024') optW.value = '512';
      if (optH && optH.value === '1024') optH.value = '512';
    }
  }
  if (imSw) {
    imSw.classList.toggle('hidden', !isImg);
    imSw.querySelectorAll('.seg-btn').forEach(btn => {
      const act = btn.dataset.imgModel === selectedImageModel;
      btn.classList.toggle('active', act);
      btn.setAttribute('aria-pressed', act ? 'true' : 'false');
    });
  }
  if (mTitle) mTitle.classList.toggle('hidden', isImg);
  const epSel = document.getElementById('chatEndpointSelect');
  if (epSel) epSel.classList.toggle('hidden', !isChat || endpointsCache.length <= 1);
  const cmSel = document.getElementById('chatModelSelect');
  const activeEp = selectedChatEndpoint();
  const hasMiniWs = !!getMiniCpmWsUrl();
  const showModelSelect = isChat && (hasMiniWs || (strataModels.length > 0 && (!activeEp || activeEp.id === 'strata-local')));
  if (cmSel) cmSel.classList.toggle('hidden', !showModelSelect);
  const attachBtn = document.getElementById('attachImgBtn');
  if (attachBtn) attachBtn.classList.toggle('hidden', !isChat);
  if (!isChat) {
    if (!keepPopover) setCvPopoverOpen(false);
    setQuickPicker('');
    clearCvNotice();
    clearPendingImage();
    if (chatVoice.active) stopChatVoice('switch');
    stopWebcam(true);
    stopScreenShare(true);
  } else if (!keepPopover) {
    setCvPopoverOpen(false);
  }
  document.getElementById('advBtn').classList.toggle('hidden', isChat);
  if (isChat) document.getElementById('advDrawer').classList.add('hidden');

  if (isImg) {
    document.getElementById('modelIcon').innerHTML = '&#10022;';
    document.getElementById('modelTitle').textContent = selectedImageModel === 'h3-image' ? 'H3 Image' : 'Klein 9B';
    document.getElementById('heroSub').textContent = i18n('hero_image');
    document.getElementById('promptInput').placeholder = i18n('ph_image');
  } else if (isVid) {
    document.getElementById('modelIcon').innerHTML = '&#9654;';
    document.getElementById('modelTitle').textContent = 'H3 Video';
    document.getElementById('heroSub').textContent = i18n('hero_video');
    document.getElementById('promptInput').placeholder = i18n('ph_video');
  } else {
    document.getElementById('modelIcon').innerHTML = '&#9679;';
    const localMdl = localSelectedChatModel();
    const title = isMiniCpmSelected()
      ? 'MiniCPM-o 5.5'
      : ((activeEp && activeEp.id !== 'strata-local')
        ? (activeEp.name || activeEp.id)
        : (shortModelName(localMdl) || (activeEp ? (activeEp.name || activeEp.id) : i18n('chat_chip'))));
    document.getElementById('modelTitle').textContent = title;
  }
  syncLiveChrome();
}

function updateModelChip() {
  const chip = document.getElementById('modelStatus');
  let ok = false;
  if (taskMode === 'image') {
    ok = selectedImageModel === 'h3-image' ? modelState.h3Image : modelState.klein;
    chip.textContent = ok ? i18n('st_ready') : i18n('st_setup');
    chip.className = 'status-chip ' + (ok ? 'ready' : 'off clickable');
  } else if (taskMode === 'video') {
    ok = modelState.h3Video;
    chip.textContent = ok ? i18n('st_ready') : i18n('st_setup');
    chip.className = 'status-chip ' + (ok ? 'ready' : 'off clickable');
  } else if (chatVoice.active) {
    ok = true;
    chip.textContent = getLiveStatusText();
    chip.className = 'status-chip ready';
  } else if (isMiniCpmSelected()) {
    const isOff = miniCpmWsStatus === 'offline';
    ok = !isOff;
    chip.textContent = isOff
      ? i18n('st_not_connected')
      : (miniCpmWsStatus === 'online' ? i18n('st_connected') : i18n('st_ready'));
    chip.className = 'status-chip ' + (isOff ? 'off clickable' : 'ready');
  } else {
    const ep = selectedChatEndpoint();
    ok = (!ep || ep.id === 'strata-local') ? (modelState.agnes || modelState.strata || !!(ep && ep.online)) : !!ep.online;
    chip.textContent = ok ? i18n('st_connected') :)FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW( i18n('st_not_connected');
    chip.className = 'status-chip ' + (ok ? 'ready' : 'off clickable');
  }
  chip.title = ok ? '' : i18n('st_setup_hint');

  const callout = document.getElementById('setupCallout');
  if (callout) {
    const showCallout = modelsLoaded && !ok && !chatVoice.active;
    callout.classList.toggle('hidden', !showCallout);
    if (showCallout) {
      const msgKey = taskMode === 'image' ? 'setup_image_msg' : (taskMode === 'video' ? 'setup_video_msg' : 'setup_chat_msg');
      setTxt('setupCalloutMsg', msgKey);
      setTxt('setupCalloutBtn', 'setup_open_models');
    }
  }
}

function onComposerKey(e) {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    submitPrompt();
  }
}

function fmtGiB(bytes) { return (bytes / (1024 ** 3)).toFixed(1) + ' GiB'; }

async function submitPrompt() {
  const input = document.getElementById('promptInput');
  const rawText = input.value.trim();
  const hasImg = taskMode === 'chat' && !!pendingImage;
  if (!rawText && !hasImg) return;
  const text = rawText || 'Describe this image.';
  input.value = '';

  if (taskMode === 'chat' && chatVoice.active && chatVoice.ready && chatVoice.ws && chatVoice.ws.readyState === WebSocket.OPEN) {
    const attached = pendingImage;
    clearPendingImage();
    const liveText = (chatVoice.modelFamily === 'felsic-local-duplex') ? text : rawText;
    sendLiveDuplexTextAndPhoto(liveText, attached ? attached.dataUrl : '');
    return;
  }

  const attached = taskMode === 'chat' ? pendingImage : null;
  const s = getOrCreateSession(text);
  document.getElementById('hero').classList.add('hidden');
  document.getElementById('hintLine').classList.add('hidden');
  const stream = document.getElementById('stream');
  stream.classList.remove('hidden');
  document.getElementById('centerStage').classList.add('has-messages');

  const turnEl = document.createElement('div');
  turnEl.className = 'turn';
  const u = document.createElement('div');
  u.className = 'bubble-user';
  if (attached && attached.dataUrl) {
    const thumb = document.createElement('img');
    thumb.className = 'bubble-img';
    thumb.src = attached.dataUrl;
    thumb.alt = attached.name || 'Attached photo';
    u.appendChild(thumb);
  }
  const txtDiv = document.createElement('div');
  txtDiv.textContent = text;
  u.appendChild(txtDiv);
  turnEl.appendChild(u);
  stream.appendChild(turnEl);
  stream.scrollTop = stream.scrollHeight;

  if (taskMode === 'image') {
    await runImageTurn(s, turnEl, text);
  } else if (taskMode === 'video') {
    await runVideoTurn(s, turnEl, text);
  } else {
    await runChatTurn(s, turnEl, text);
  }
  renderHistory();
}

async function runImageTurn(session, turnEl, prompt) {
  const mdl = selectedImageModel || 'klein-9b';
  const record = { kind: 'image', model: mdl, prompt };
  session.turns.push(record);
  saveSessions();

  const card = document.createElement('div');
  card.className = 'media-card';
  card.innerHTML = buildLoadingCardHtml(i18n('creating_img'), 4);
  turnEl.appendChild(card);

  const defaultSteps = mdl === 'h3-image' ? 6 : 4;
  const rawSteps = parseInt(document.getElementById('optSteps').value, 10);
  const payload = {
    model: mdl,
    prompt,
    width: parseInt(document.getElementById('optW').value, 10) || 512,
    height: parseInt(document.getElementById('optH').value, 10) || 512,
    steps: (Number.isFinite(rawSteps) && rawSteps > 0) ? rawSteps : defaultSteps,
    seed: parseInt(document.getElementById('optSeed').value, 10) || 42
  };

  let r, job;
  try {
    r = await fetch(API_BASE + '/v1/images/generations', {
      method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload)
    });
    job = await r.json();
  } catch (e) {
    record.error = 'Local engine unreachable.';
    saveSessions();
    const errEl = document.createElement('div');
    errEl.className = 'bubble-err';
    errEl.textContent = record.error;
    card.replaceWith(errEl);
    return;
  }

  if (!r.ok) {
    const friendly = (job.message === 'split_mode_active_switch_to_cross_required')
      ? i18n('split_err')
      : (job.message || job.error || i18n('start_err'));
    record.error = friendly;
    saveSessions();
    const errEl = document.createElement('div');
    errEl.className = 'bubble-err';
    errEl.textContent = friendly;
    card.replaceWith(errEl);
    return;
  }

  record.job_id = job.id;
  saveSessions();
  pollMediaJob(session, record, card, false, mdl);
}

async function runVideoTurn(session, turnEl, prompt) {
  const record = { kind: 'video', model: 'h3-video', prompt };
  session.turns.push(record);
  saveSessions();

  const card = document.createElement('div');
  card.className = 'media-card';
  card.innerHTML = buildLoadingCardHtml(i18n('creating_vid'), 4);
  turnEl.appendChild(card);

  const rawSteps = parseInt(document.getElementById('optSteps').value, 10);
  const payload = {
    model: 'h3-video',
    prompt,
    width: parseInt(document.getElementById('optW').value, 10) || 512,
    height: parseInt(document.getElementById('optH').value, 10) || 512,
    steps: (Number.isFinite(rawSteps) && rawSteps > 0) ? rawSteps : 8,
    frames: 16,
    fps: 24,
    seed: parseInt(document.getElementById('optSeed').value, 10) || 42
  };

  let r, job;
  try {
    r = await fetch(API_BASE + '/v1/videos/generations', {
      method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload)
    });
    job = await r.json();
  } catch (e) {
    record.error = 'Local engine unreachable.';
    saveSessions();
    const errEl = document.createElement('div');
    errEl.className = 'bubble-err';
    errEl.textContent = record.error;
    card.replaceWith(errEl);
    return;
  }

  if (!r.ok) {
    const friendly = (job.message === 'split_mode_active_switch_to_cross_required')
      ? i18n('split_err')
      : (job.message || job.error || i18n('start_err'));
    record.error = friendly;
    saveSessions();
    const errEl = document.createElement('div');
    errEl.className = 'bubble-err';
    errEl.textContent = friendly;
    card.replaceWith(errEl);
    return;
  }

  record.job_id = job.id;
  saveSessions();
  pollMediaJob(session, record, card, true, 'h3-video');
}

async function runMiniCpmTurnBasedChat(session, record, b, text, attached, priorTurns) {
  const wsUrl = getMiniCpmWsUrl();
  if (!wsUrl) {
    b.className = 'bubble-err';
    b.style.color = '';
    b.textContent = 'MiniCPM-o 5.5 WebSocket URL not configured.';
    record.error = b.textContent;
    saveSessions();
    return;
  }

  abortActiveMiniCpmTurn('Superseded by new message.');
  const myGen = ++activeMiniCpmTurnGen;

  let jpegB64 = '';
  if (attached && attached.dataUrl) {
    try {
      jpegB64 = await new Promise((resolve, reject) => {
        dataUrlToJpegBase64(attached.dataUrl, resolve, (err) => reject(new Error(err || 'Image encoding error')));
      });
    } catch (e) {
      b.className = 'bubble-err';
      b.style.color = '';
      b.textContent = e.message;
      record.error = e.message;
      saveSessions();
      return;
    }
    if (myGen !== activeMiniCpmTurnGen) return;
  }

  const sysByLang = {
    fr: 'Tu es Felsic Assistant. Réponds de manière claire, précise et concise dans la langue de l’utilisateur (par défaut en français).',
    es: 'Eres Felsic Assistant. Responde de forma clara, precisa y concisa en el idioma del usuario (por defecto en español).',
    en: 'You are Felsic Assistant. Reply clearly, accurately, and concisely in the user’s language (defaulting to English).'
  };
  const messages = [{ role: 'system', content: sysByLang[currentLang] || sysByLang.en }];
  (priorTurns || []).slice(-8).forEach(t => {
    if (t && t.kind === 'chat' && !t.error &&
        typeof t.prompt === 'string' && t.prompt &&
        typeof t.reply === 'string' && t.reply) {
      messages.push({ role: 'user', content: t.prompt });
      messages.push({ role: 'assistant', content: t.reply });
    }
  });
  const userContent = jpegB64
    ? [{ type: 'text', text }, { type: 'image_url', image_url: { url: 'data:image/jpeg;base64,' + jpegB64 } }]
    : text;
  messages.push({ role: 'user', content: userContent });

  await new Promise((resolve) => {
    let ws = null;
    let settled = false;
    let reply = '';
    let timeoutId = null;

    const resetInactivityTimer = () => {
      if (timeoutId) clearTimeout(timeoutId);
      timeoutId = setTimeout(() => finish('MiniCPM-o 5.5 request timed out.'), 60000);
    };

    const finish = (errMsg = '', skipCloseMsg = false) => {
      if (settled) return;
      settled = true;
      if (timeoutId) { clearTimeout(timeoutId); timeoutId = null; }
      if (activeMiniCpmTurnGen === myGen) activeMiniCpmTurnAbort = null;
      if (ws) {
        ws.onopen = ws.onmessage = ws.onerror = ws.onclose = null;
        if (!skipCloseMsg && ws.readyState === WebSocket.OPEN) {
          try { ws.send(JSON.stringify({ type: 'session.close' })); } catch (e) {}
        }
        try { ws.close(); } catch (e) {}
        ws = null;
      }
      if (errMsg) {
        if (reply) {
          b.style.color = '';
          b.textContent = reply + '\n[' + errMsg + ']';
          record.reply = b.textContent;
          record.error = errMsg;
        } else {
          b.className = 'bubble-err';
          b.style.color = '';
          b.textContent = errMsg;
          record.error = errMsg;
        }
      } else if (!reply) {
        const emptyErr = 'Empty response from MiniCPM-o 5.5.';
        b.className = 'bubble-err';
        b.style.color = '';
        b.textContent = emptyErr;
        record.error = emptyErr;
      } else {
        b.style.color = '';
        b.textContent = reply;
        record.reply = reply;
      }
      saveSessions();
      const stream = document.getElementById('stream');
      if (b.isConnected && stream) stream.scrollTop = stream.scrollHeight;
      resolve();
    };

    activeMiniCpmTurnAbort = (reason) => finish(reason || 'Cancelled.', false);
    resetInactivityTimer();

    try {
      ws = new WebSocket(wsUrl);
    } catch (e) {
      miniCpmWsStatus = 'offline';
      updateModelChip();
      finish('Invalid MiniCPM-o 5.5 WS URL: ' + e.message, true);
      return;
    }

    ws.onopen = () => {
      miniCpmWsStatus = 'online';
      updateModelChip();
      resetInactivityTimer();
      try {
        // Use max_slice_nums: 1 in turn_based mode to avoid upstream llama-omni-server multi-slice OOB prefill bug.
        ws.send(JSON.stringify({
          type: 'session.init',
          payload: {
            mode: 'turn_based',
            use_tts: false,
            generate_audio: false,
            max_slice_nums: 1
          }
        }));
      } catch (e) {
        finish('Failed to initialize MiniCPM-o 5.5 session: ' + e.message, true);
      }
    };
    ws.onmessage = (m) => {
      let ev = null;
      try { ev = JSON.parse(m.data); } catch (e) { return; }
      const et = ev.type || '';
      if (et === 'session.created') {
        resetInactivityTimer();
        try {
          ws.send(JSON.stringify({
            type: 'input.append',
            input: {
              input_id: 'tb_' + Date.now(),
              messages,
              streaming: true,
              generation: { max_new_tokens: 768 },
              image: { max_slice_nums: 1 },
              tts: { enabled: false },
              use_tts_template: false
            }
          }));
        } catch (e) {
          finish('Failed to send prompt to MiniCPM-o 5.5: ' + e.message, true);
        }
      } else if (et === 'response.output.delta' && ev.kind === 'text' && ev.text) {
        resetInactivityTimer();
        if (!reply) b.style.color = '';
        reply += ev.text;
        b.textContent = reply;
        const stream = document.getElementById('stream');
        if (b.isConnected && stream) stream.scrollTop = stream.scrollHeight;
      } else if (et === 'response.done') {
        if (!)FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW(reply && ev.text) reply = ev.text;
        finish();
      } else if (et === 'error' || et === 'response.error') {
        const msg = (ev.error && typeof ev.error === 'string') ? ev.error : (ev.message || 'MiniCPM-o 5.5 error');
        finish(msg);
      } else if (et === 'session.closed') {
        const diag = ev.diagnostic && ev.diagnostic.message ? ev.diagnostic.message : (ev.reason || 'session_closed');
        finish('MiniCPM-o 5.5 closed: ' + diag, true);
      }
    };
    ws.onerror = () => {
      miniCpmWsStatus = 'offline';
      updateModelChip();
      finish('MiniCPM-o 5.5 WS unreachable: ' + wsUrl, true);
    };
    ws.onclose = () => {
      if (!settled) finish(reply ? 'MiniCPM-o 5.5 connection closed early.' : ('MiniCPM-o 5.5 connection closed: ' + wsUrl), true);
    };
  });
}

async function runChatTurn(session, turnEl, text) {
  const priorTurns = (session.turns || []).slice();
  const record = { kind: 'chat', prompt: text };
  session.turns.push(record);

  const b = document.createElement('div');
  b.className = 'bubble-bot';
  b.style.color = 'var(--muted)';
  b.textContent = i18n('thinking');
  turnEl.appendChild(b);

  const attached = pendingImage;
  if (attached && attached.dataUrl && attached.dataUrl.length < 180000) {
    record.image_preview = attached.dataUrl;
  }
  clearPendingImage();

  const isSlashMediaCmd = !attached && (text.startsWith('/image ') || text.startsWith('/h3-image ') ||
    text.startsWith('/video ') || text.startsWith('/h3-video '));
  if (isMiniCpmSelected() && !isSlashMediaCmd) {
    await runMiniCpmTurnBasedChat(session, record, b, text, attached, priorTurns);
    return;
  }

  const ep = selectedChatEndpoint();
  const isLocalStrata = !ep || ep.id === 'strata-local';
  const localMdl = localSelectedChatModel();
  const modelToSend = (isLocalStrata && localMdl && strataModels.includes(localMdl))
    ? localMdl
    : ((ep && ep.default_model) ? ep.default_model : 'strata-llm');
  const msgContent = attached
    ? [{ type: 'text', text }, { type: 'image_url', image_url: { url: attached.dataUrl } }]
    : text;
  const messages = [];
  priorTurns.slice(-10).forEach(t => {
    if (t && t.kind === 'chat' && !t.error &&
        typeof t.prompt === 'string' && t.prompt &&
        typeof t.reply === 'string' && t.reply) {
      messages.push({ role: 'user', content: t.prompt });
      messages.push({ role: 'assistant', content: t.reply });
    }
  });
  messages.push({ role: 'user', content: msgContent });
  const wantStream = !isSlashMediaCmd && !ep && (modelToSend === 'agnes-3.1-flash' || (modelState.agnes && !modelState.strata));
  const payload = { model: modelToSend, stream: wantStream, messages };
  if (ep) payload.endpoint_id = ep.id;
  try {
    const r = await fetch(API_BASE + '/v1/chat/completions', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify(payload)
    });
    if (isLocalStrata && !isSlashMediaCmd && r.ok && modelToSend !== 'agnes-3.1-flash' && !modelState.strata) {
      modelState.strata = true;
      updateModelSub();
      updateModelChip();
    } else if (isLocalStrata && !isSlashMediaCmd && r.status === 503 && modelState.strata) {
      modelState.strata = false;
      updateModelSub();
      updateModelChip();
    }
    const ctype = (r.headers.get('content-type') || '').toLowerCase();
    if (r.ok && ctype.includes('text/event-stream') && r.body && r.body.getReader) {
      b.style.color = '';
      b.textContent = '';
      b.dataset.rawText = '';
      const reader = r.body.getReader();
      const decoder = new TextDecoder('utf-8');
      let buf = '';
      let fullReply = '';
      let streamErr = '';
      let usedModel = modelToSend;
      let chunkCount = 0;
      let tFirst = 0;
      let serverTps = 0;
      const streamEl = document.getElementById('stream');
      const processSseLine = (rawLine) => {
        const line = rawLine.trim();
        if (!line.startsWith('data:')) return;
        const payload = line.slice(5).trim();
        if (!payload || payload === '[DONE]') return;
        try {
          const j = JSON.parse(payload);
          if (j && j.error) {
            streamErr = typeof j.error === 'string' ? j.error : (j.error.message || JSON.stringify(j.error));
            return;
          }
          if (j && typeof j.model === 'string' && j.model) usedModel = j.model;
          if (j && j.timings && typeof j.timings.predicted_per_second === 'number' && j.timings.predicted_per_second > 0) {
            serverTps = j.timings.predicted_per_second;
          }
          const delta = j && j.choices && j.choices[0] && j.choices[0].delta ? j.choices[0].delta : null;
          if (delta && typeof delta.reasoning_content === 'string' && delta.reasoning_content) {
            if (!tFirst) tFirst = performance.now();
            chunkCount += 1;
            record.reasoning = (record.reasoning || '') + delta.reasoning_content;
            let box = b.previousElementSibling;
            if (!box || !box.classList.contains('think-box')) {
              box = document.createElement('details');
              box.className = 'think-box';
              const sum = document.createElement('summary');
              sum.textContent = i18n('reasoning_label');
              const bodyDiv = document.createElement('div');
              bodyDiv.className = 'think-body';
              box.appendChild(sum);
              box.appendChild(bodyDiv);
              if (b.parentNode) b.parentNode.insertBefore(box, b);
            }
            const bodyDiv = box.querySelector('.think-body');
            if (bodyDiv) bodyDiv.textContent += delta.reasoning_content;
            if (box.open && streamEl) streamEl.scrollTop = streamEl.scrollHeight;
          }
          if (delta && typeof delta.content === 'string' && delta.content) {
            if (!tFirst) tFirst = performance.now();
            chunkCount += 1;
            fullReply = appendBotBubbleChunk(b, delta.content);
            if (streamEl) streamEl.scrollTop = streamEl.scrollHeight;
          }
        } catch (e) {}
      };
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split('\n');
        buf = lines.pop() || '';
        for (const rawLine of lines) processSseLine(rawLine);
      }
      if (buf.trim()) processSseLine(buf);
      if (streamErr && !fullReply) {
        const orphan = b.previousElementSibling;
        if (orphan && orphan.classList.contains('think-box')) orphan.remove();
        cancelBotBubbleRender(b);
        delete b.dataset.rawText;
        record.error = streamErr;
        b.className = 'bubble-err';
        b.textContent = streamErr;
      } else if (!fullReply) {
        cancelBotBubbleRender(b);
        delete b.dataset.rawText;
        record.error = 'Empty streaming response.';
        b.className = 'bubble-err';
        b.textContent = record.error;
      } else {
        record.reply = fullReply;
        flushBotBubbleRender(b);
        record.model = usedModel;
        const dtS = tFirst ? Math.max(0.001, (performance.now() - tFirst) / 1000) : 0;
        const label = usedModel === 'agnes-3.1-flash' ? 'Agnes 3.1 Flash · Felsic' : usedModel;
        const effTps = serverTps > 0 ? serverTps : ((chunkCount > 1 && dtS > 0) ? (chunkCount / dtS) : 0);
        const tps = effTps > 0 ? (' · ' + effTps.toFixed(1) + ' tok/s') : '';
        const meta = document.createElement('div');
        meta.style.cssText = 'font-size:11px;color:var(--muted);margin-top:4px;';
        meta.textContent = label + tps;
        turnEl.appendChild(meta);
      }
      saveSessions();
      if (streamEl && b.isConnected) streamEl.scrollTop = streamEl.scrollHeight;
      return;
    }
    const txt = await r.text();
    if (!r.ok) {
      let friendly = 'Request failed (HTTP ' + r.status + ').';
      try {
        const j = JSON.parse(txt);
        if (j && j.error) {
          const errStr = typeof j.error === 'string' ? j.error : (j.error.message || JSON.stringify(j.error));
          friendly = errStr + (j.hint ? ' - ' + j.hint : '');
        }
      } catch (e) {
        const trimmed = (txt || '').trim();
        const isHtml = /^\s*<(!doctype|html|head|body)/i.test(trimmed);
        if (isHtml) {
          if (r.status === 524 || r.status === 504) {
            friendly = 'Request timed out (HTTP ' + r.status + '). The model may still be loading or generating — please retry.';
          } else if (r.status === 502 || r.status === 503) {
            friendly = 'Upstream engine unavailable (HTTP ' + r.status + '). Please retry in a moment.';
          } else {
            friendly = 'Request failed (HTTP ' + r.status + ').';
          }
        } else if (trimmed) {
          friendly = trimmed.slice(0, 240);
        }
      }
      cancelBotBubbleRender(b);
      b.className = 'bubble-err';
      b.style.color = '';
      delete b.dataset.rawText;
      b.textContent = friendly;
      record.error = friendly;
    } else {
      b.style.color = '';
      let reply = txt;
      try {
        const j = JSON.parse(txt);
        const rawContent = j && j.choices && j.choices[0] && j.choices[0].message ? j.choices[0].message.content : null;
        if (typeof rawContent === 'string') {
          reply = rawContent;
        } else if (Array.isArray(rawContent)) {
          reply = rawContent.map(p => (p && typeof p.text === 'string') ? p.text : '').filter(Boolean).join('\n') || JSON.stringify(rawContent);
        } else if (rawContent !== null && rawContent !== undefined) {
          reply = JSON.stringify(rawContent);
        }
      } catch (e) {}
      setBotBubbleContent(b, reply, false);
      record.reply = reply;
    }
  } catch (e) {
    cancelBotBubbleRender(b);
    b.className = 'bubble-err';
    b.style.color = '';
    delete b.dataset.rawText;
    b.textContent = 'Local engine unreachable.';
    record.error = b.textContent;
  }
  saveSessions();
  document.getElementById('stream').scrollTop = document.getElementById('stream').scrollHeight;
}

async function refreshGpus() {
  try {
    const r = await fetch(API_BASE + '/v1/system/gpus');
    if (r.status === 401) {
      document.getElementById('offlineBanner').classList.add('hidden');
      return;
    }
    const data = await r.json();
    document.getElementById('offlineBanner').classList.add('hidden');
    gpuMode = data.mode;
    gpuCount = Array.isArray(data.gpus) ? data.gpus.length : 0;
    gpuSingleMaxBytes = 0;
    gpuTotalVramBytes = 0;
    if (Array.isArray(data.gpus)) {
      data.gpus.forEach(g => {
        const tot = Number(g.total_vram_bytes) || 0;
        if (tot > gpuSingleMaxBytes) gpuSingleMaxBytes = tot;
        gpuTotalVramBytes += tot;
      });
    }
    updateGpuModeButtons();

    if (!data.gpus.length) {
      document.getElementById('sbGpuTitle').textContent = 'No CUDA GPU';
      document.getElementById('sbGpuSub').textContent = 'CPU fallback mode';
      document.getElementById('sbDot').className = 'dot off';
      document.getElementById('gpuGrid').innerHTML = '<div class="card">No CUDA devices detected.</div>';
      return;
    }

    document.getElementById('sbDot').className = 'dot';
    document.getElementById('sbGpuTitle').textContent = data.gpus.length >= 2 ? `Dual-GPU · ${gpuMode}` : data.gpus[0].name;
    document.getElementById('sbGpuSub').textContent = data.gpus.map(g => `GPU ${g.index}: ${fmtGiB(g.free_vram_bytes)} free`).join(' · ');

    document.getElementById('gpuGrid').innerHTML = data.gpus.map(g => {
      const used = Math.max(0, g.total_vram_bytes - g.free_vram_bytes) + g.leased_vram_bytes;
      const pct = Math.min(100, (used / Math.max(1, g.total_vram_bytes)) * 100);
      const role = (gpuMode === 'cross' && data.gpus.length >= 2) ? (g.index === 0 ? i18n('role_chat') : i18n('role_media')) : i18n('role_shared');
      return `<div class="card">)FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW(
        <div style="display:flex;justify-content:space-between;align-items:center">
          <h3>GPU ${g.index} · ${role}</h3>
          <span class="badge">${fmtGiB(g.free_vram_bytes)} free</span>
        </div>
        <div style="font-size:12px;color:var(--muted);margin-top:4px">${escapeHtml(g.name)}</div>
        <div class="vram-bar"><i style="width:${pct.toFixed(1)}%"></i></div>
        <div style="display:flex;justify-content:space-between;font-size:11px;color:var(--subtle)">
          <span>Total: ${fmtGiB(g.total_vram_bytes)}</span>
          <span>Leased: ${fmtGiB(g.leased_vram_bytes)}</span>
        </div>
      </div>`;
    }).join('');
  } catch (e) {
    document.getElementById('offlineBanner').classList.remove('hidden');
  }
}

async function toggleGpuMode() {
  if (gpuCount < 2) return;
  const next = gpuMode === 'cross' ? 'split' : 'cross';
  await fetch(API_BASE + '/v1/system/mode', {
    method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({mode: next})
  });
  refreshGpus();
}

function rebuildChatModelSelect() {
  const cmSel = document.getElementById('chatModelSelect');
  if (!cmSel) return;
  const ep = selectedChatEndpoint();
  const isRemoteEp = !!(ep && ep.id !== 'strata-local');
  const miniUrl = getMiniCpmWsUrl();
  cmSel.innerHTML = '';
  const validValues = [];

  if (isRemoteEp) {
    const epOpt = document.createElement('option');
    epOpt.value = '';
    epOpt.textContent = ep.default_model ? shortModelName(ep.default_model) : (ep.name || ep.id);
    epOpt.title = ep.url || ep.id;
    cmSel.appendChild(epOpt);
    validValues.push('');
  } else {
    strataModels.forEach(id => {
      const opt = document.createElement('option');
      opt.value = id;
      opt.textContent = shortModelName(id);
      opt.title = id;
      cmSel.appendChild(opt);
      validValues.push(id);
    });
  }
  if (miniUrl) {
    const opt = document.createElement('option');
    opt.value = MINICPM_CHAT_MODEL_ID;
    opt.textContent = minicpmHostLabel(miniUrl);
    opt.title = miniUrl;
    cmSel.appendChild(opt);
    validValues.push(MINICPM_CHAT_MODEL_ID);
  }

  const showSelect = taskMode === 'chat' && (miniUrl ? validValues.length > 0 : (!isRemoteEp && validValues.length > 0));
  if (validValues.length > 0) {
    if (savedChatModelPref && validValues.includes(savedChatModelPref)) {
      selectedChatModel = savedChatModelPref;
    } else if (!validValues.includes(selectedChatModel)) {
      selectedChatModel = validValues[0];
    }
    cmSel.value = selectedChatModel;
    cmSel.classList.toggle('hidden', !showSelect);
  } else {
    selectedChatModel = '';
    cmSel.classList.add('hidden');
  }

  if (taskMode === 'chat') {
    const titleEl = document.getElementById('modelTitle');
    if (titleEl) {
      const localMdl = localSelectedChatModel();
      titleEl.textContent = isMiniCpmSelected()
        ? 'MiniCPM-o 5.5'
        : (isRemoteEp
          ? (ep.name || ep.id)
          : (shortModelName(localMdl) || (ep ? (ep.name || ep.id) : i18n('chat_chip'))));
    }
  }
  updateModelSub();
  updateModelChip();
}

async function refreshStrataModels() {
  if (!modelState.strata) {
    strataModels = [];
    rebuildChatModelSelect();
    return;
  }
  try {
    const r = await fetch(API_BASE + '/v1/strata/models');
    if (!r.ok) {
      rebuildChatModelSelect();
      return;
    }
    const data = await r.json();
    const arr = Array.isArray(data.data) ? data.data : [];
    strataModels = arr.map(m => (m && typeof m.id === 'string') ? m.id : '').filter(Boolean);
    rebuildChatModelSelect();
  } catch (e) {
    rebuildChatModelSelect();
  }
}

async function refreshModels() {
  try {
    const r = await fetch(API_BASE + '/v1/models');
    const data = await r.json();
    const list = Array.isArray(data.data) ? data.data : [];
    const agnesEntry = list.find(m => m && m.id === 'agnes-3.1-flash');
    const strataEntry = list.find(m => m && m.id === 'strata-llm');
    const kleinEntry = list.find(m => m && m.id === 'klein-9b');
    const h3ImgEntry = list.find(m => m && m.id === 'h3-image');
    const h3VidEntry = list.find(m => m && m.id === 'h3');
    modelState.agnes = !!(agnesEntry && (agnesEntry.status === 'ready' || agnesEntry.status === 'available'));
    modelState.strata = !!(strataEntry && strataEntry.status === 'attached');
    modelState.klein = !!(kleinEntry && kleinEntry.status === 'ready');
    modelState.h3Image = !!(h3ImgEntry && h3ImgEntry.status === 'ready');
    modelState.h3Video = !!(h3VidEntry && h3VidEntry.status === 'ready');
    modelsLoaded = true;
    syncLiveChrome(false);
    refreshStrataModels();

    const strataAdapter = (strataEntry && strataEntry.adapter) ? strataEntry.adapter : {};
    const strataState = strataAdapter.state || (modelState.strata ? 'connected' : 'not_installed');
    const rawInstallUrl = strataAdapter.install_url || 'https://github.com/cobra91/Strata-DualGPU/releases';
    const installUrl = (typeof rawInstallUrl === 'string' && rawInstallUrl.startsWith('https://'))
      ? rawInstallUrl
      : 'https://github.com/cobra91/Strata-DualGPU/releases';
    const strataDesc = modelState.strata
      ? i18n('strata_desc_connected')
      : (strataState === 'binary_ready' ? i18n('strata_desc_binary') : i18n('strata_desc_missing'));

    const expert = document.body.classList.contains('expert');
    const labels = {
      'agnes-3.1-flash': { title: 'Agnes 3.1 Flash', desc: modelState.agnes ? i18n('sub_chat_ready') : i18n('sub_chat_off') },
      'strata-llm': { title: 'Strata Chat LLM', desc: strataDesc },
      'klein-9b': { title: i18n('klein_title'), desc: modelState.klein ? i18n('klein_desc_ready') : i18n('klein_desc_missing') },
      'minicpm-o-5.5': { title: i18n('minicpm_title'), desc: expert ? i18n('minicpm_desc_expert') : i18n('minicpm_desc') },
      'h3-image': { title: i18n('h3_img_title'), desc: modelState.h3Image ? i18n('h3_img_desc_ready') : i18n('h3_img_desc_missing') },
      'h3': { title: i18n('h3_title'), desc: modelState.h3Video ? i18n('h3_desc_ready') : i18n('h3_desc_missing') }
    };
    const minicpmEp = endpointsCache.find(e => e.id === 'minicpm-o-5.5');
    let savedMiniWs = '';
    try { savedMiniWs = localStorage.getItem(MINICPM_WS_KEY) || ''; } catch (e) {}
    const wsInVal = (document.getElementById('cvWsUrl') || {}).value || '';
    const minicpmReady = !!(savedMiniWs || (minicpmEp && minicpmEp.online) || (wsInVal && !isDefaultLocalWsUrl(wsInVal)));

    const coreList = list.filter(m => m && typeof m.id === 'string' && !m.id.startsWith('endpoint:'));
    const grid = document.getElementById('modelsGrid');
    grid.innerHTML = coreList.map(m => {
      const isLoaded = !!m.loaded;
      const isAvail = m.status === 'available';
      const ok = (m.status === 'ready' || m.status === 'attached' || isAvail) || (m.id === 'minicpm-o-5.5' && minicpmReady);
      const info = labels[m.id] || { title: m.id, desc: m.kind };
      const pillLabel = (m.status === 'ready' || m.status === 'attached' || (m.id === 'minicpm-o-5.5' && minicpmReady))
        ? i18n('st_ready')
        : (isAvail ? i18n('st_on_demand') : (m.status === 'planned_phase4' ? i18n('st_coming_soon') : (m.id === 'minicpm-o-5.5' ? i18n('st_setup') : i18n('st_not_connected'))));
      let actionHtml = '';
      if (m.id === 'agnes-3.1-flash' && isLoaded) {
        actionHtml = `<div style="margin-top:10px;display:flex;gap:8px;align-items:center">
          <button type="button" class="pill-btn" data-unload-model="agnes-3.1-flash">${escapeHtml(i18n('unload_btn'))}</button>
        </div>`;
      } else if (m.id === 'strata-llm' && !modelState.strata) {
        if (strataState === 'binary_ready') {
          actionHtml = `<div style="margin-top:10px;display:flex;gap:8px;align-items:center">
            <button type="button" class="pill-btn active" id="strataConnectBtn">${escapeHtml(i18n('strata_connect_btn'))}</button>
            <span id="strataActionMsg" role="status" aria-live="polite" style="font-size:11px;color:var(--muted)"></span>
          </div>`;
        } else {
          actionHtml = `<div style="margin-top:10px;display:flex;gap:8px;align-items:center;flex-wrap:wrap">
            <a class="pill-btn active" href="${escapeHtml(installUrl)}" target="_blank" rel="noopener noreferrer" style="text-decoration:none">${escapeHtml(i18n('strata_install_btn'))}</a>
            <button type="button" class="pill-btn" id="strataConnectBtn">${escapeHtml(i18n('strata_detect_btn'))}</button>
            <span id="strataActionMsg" role="status" aria-live="polite" style="font-size:11px;color:var(--muted)"></span>
          </div>`;
        }
      } else if (m.id === 'minicpm-o-5.5') {
        const curUrl = savedMiniWs || (minicpmEp ? minicpmEp.url : (minicpmReady ? wsInVal : ''));
        actionHtml = `<div style="margin-top:10px;display:flex;flex-direction:column;gap:8px">
          <div class="expert-only" style="display:flex;gap:6px;flex-wrap:wrap">
            <input type="text" class="ep-input" id="minicpmUrlInput" style="flex:1;min-width:170px" value="${escapeHtml(curUrl)}" placeholder="${escapeHtml(i18n('minicpm_url_ph'))}" />
            <button type="button" class="pill-btn active" id="minicpmConnectBtn">${escapeHtml(i18n('minicpm_connect_btn'))}</button>
          </div>
          <div style="display:flex;gap:6px;flex-wrap:wrap">
            ${minicpmReady ? `<button type="button" class="pill-btn active" id="minicpmUseBtn">${escapeHtml(i18n('minicpm_use_btn'))}</button>` : ''}
            ${isLoaded ? `<button type="button" class="pill-btn" data-unload-model="minicpm-o-5.5">${escapeHtml(i18n('unload_btn'))}</button>` : ''}
          </div>
          <span id="minicpmActionMsg" class="expert-only" role="status" aria-live="polite" style="font-size:11px;color:var(--muted)"></span>
        </div>`;
      }
      return `<div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center">
          <h3>${escapeHtml(info.title)}</h3>
          <span class="badge ${ok ? 'completed' : ''}">${escapeHtml(pillLabel)}</span>
        </div>
        <div style="font-size:12px;color:var(--muted);margin-top:8px">${escapeHtml(info.desc)}</div>
        ${actionHtml}
      </div>`;
    }).join('');
    const connectBtn = document.getElementById('strataConnectBtn');
    if (connectBtn) {
      connectBtn.addEventListener('click', connectStrata);
    }
    const miniConnBtn = document.getElementById('minicpmConnectBtn');
    if (miniConnBtn) {
      miniConnBtn.addEventListener('click', connectMiniCpmO55);
    }
    const miniUseBtn = document.getElementById('minicpmUseBtn');
    if (miniUseBtn) {
      miniUseBtn.addEventListener('click', e => {
        e.stopPropagation();
        useMiniCpmO55InChat();
      });
    }
    grid.querySelectorAll('[data-unload-model]').forEach(btn => {
      btn.addEventListener('click', async () => {
        const target = btn.getAttribute('data-unload-model');
        if (!target) return;
        btn.disabled = true;
        let errMsg = '';
        try {
          const headers = { 'Content-Type': 'application/json' };
          if (apiToken) headers['Authorization'] = 'Bearer ' + apiToken;
          if (FELSIC_TOKEN) headers['X-Felsic-Token'] = FELSIC_TOKEN;
          const r = await fetch(API_BASE + '/v1/models/unload', {
            method: 'POST',
            headers,
            body: JSON.stringify({ model: target })
          });
          if (r.ok) {
            refreshModels();
            if (typeof refreshMonitor === 'function') refreshMonitor();
          } else {
            errMsg = 'HTTP ' + r.status;
            try {
              const j = await r.json();
              if (j && j.error) errMsg += ' · ' + j.error + (j.hint ? ' (' + j.hint + ')' : '');
            } catch (_) {}
          }
        } catch (e) {
          errMsg = String((e && e.message) || e);
        } finally {
          btn.disabled = false;
        )FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW(}
        if (errMsg && btn.parentNode) {
          let errSpan = btn.parentNode.querySelector('.unload-msg');
          if (!errSpan) {
            errSpan = document.createElement('span');
            errSpan.className = 'unload-msg';
            errSpan.setAttribute('role', 'status');
            errSpan.setAttribute('aria-live', 'polite');
            errSpan.style.cssText = 'font-size:11px;color:var(--red)';
            btn.parentNode.appendChild(errSpan);
          }
          errSpan.textContent = errMsg;
        }
      });
    });
    refreshStrataProfiles(strataAdapter.active_profile || '');
    refreshCatalog();
  } catch (e) {}
}

async function refreshStrataProfiles(activeProfileId) {
  const heading = document.getElementById('profilesHeading');
  const grid = document.getElementById('profilesGrid');
  if (!grid || !heading) return;
  try {
    const r = await fetch(API_BASE + '/v1/strata/profiles');
    if (!r.ok) return;
    const data = await r.json();
    const list = Array.isArray(data.profiles) ? data.profiles : [];
    if (!list.length) {
      heading.classList.add('hidden');
      grid.innerHTML = '';
      return;
    }
    heading.textContent = i18n('profiles_title');
    heading.classList.remove('hidden');
    grid.innerHTML = list.map(p => {
      const isActive = (activeProfileId && p.id === activeProfileId);
      const tags = [];
      if (p.has_vision) tags.push('Vision');
      if (p.has_mtp) tags.push('MTP');
      if (p.has_dflash) tags.push('DFlash');
      const sub = [p.id].concat(tags).join(' · ');
      const btnTxt = isActive ? i18n('profile_stop_btn') : i18n('profile_load_btn');
      const btnCls = isActive ? 'pill-btn' : 'pill-btn active';
      return `<div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px">
          <h3>${escapeHtml(p.shape_title || p.id)}</h3>
          ${isActive ? `<span class="badge completed">${escapeHtml(i18n('profile_active'))}</span>` : ''}
        </div>
        <div style="font-size:12px;color:var(--muted);margin-top:6px">${escapeHtml(sub)}</div>
        <div style="margin-top:10px;display:flex;gap:8px;align-items:center">
          <button type="button" class="${btnCls}" data-profile-id="${escapeHtml(p.id)}" data-profile-active="${isActive ? '1' : '0'}">${escapeHtml(btnTxt)}</button>
          <span class="profile-msg" role="status" aria-live="polite" style="font-size:11px;color:var(--muted)"></span>
        </div>
      </div>`;
    }).join('');
    grid.querySelectorAll('button[data-profile-id]').forEach(btn => {
      btn.addEventListener('click', () => {
        const pid = btn.getAttribute('data-profile-id') || '';
        const isAct = btn.getAttribute('data-profile-active') === '1';
        const msg = btn.parentElement ? btn.parentElement.querySelector('.profile-msg') : null;
        if (isAct) {
          stopStrataProfile(btn, msg);
        } else {
          launchStrataProfile(pid, btn, msg);
        }
      });
    });
  } catch (e) {}
}

let strataLaunchPoll = null;

function clearStrataLaunchPoll() {
  if (strataLaunchPoll !== null) {
    clearTimeout(strataLaunchPoll);
    strataLaunchPoll = null;
  }
}

async function launchStrataProfile(profileId, btn, msg) {
  clearStrataLaunchPoll();
  if (btn) btn.disabled = true;
  if (msg) msg.textContent = i18n('profile_starting');
  try {
    const r = await fetch(API_BASE + '/v1/strata/launch', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ profile_id: profileId })
    });
    if (r.status === 202 || r.ok) {
      await refreshModels();
      await refreshEndpoints();
      // Poll briefly with chained setTimeout until Strata HTTP endpoint answers on managed port.
      let tries = 0;
      const pollOnce = async () => {
        tries += 1;
        try {
          const mr = await fetch(API_BASE + '/v1/models');
          if (mr.ok) {
            const md = await mr.json();
            const se = Array.isArray(md.data) ? md.data.find(x => x && x.id === 'strata-llm') : null;
            if (se && se.status === 'attached') {
              strataLaunchPoll = null;
              await refreshModels();
              await refreshEndpoints();
              return;
            }
          }
        } catch (e) {}
        if (tries < 30 && strataLaunchPoll !== null) {
          strataLaunchPoll = setTimeout(pollOnce, 2000);
        } else {
          strataLaunchPoll = null;
        }
      };
      strataLaunchPoll = setTimeout(pollOnce, 2000);
    } else if (msg) {
      let detail = '';
      try {
        const errBody = await r.json();
        if (errBody && typeof errBody.error === 'string' && errBody.error) detail = ` (${errBody.error})`;
      } catch (e) {}
      msg.textContent = i18n('profile_error') + detail;
    }
  } catch (e) {
    if (msg) msg.textContent = i18n('profile_error');
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function stopStrataProfile(btn, msg) {
  clearStrataLaunchPoll();
  if (btn) btn.disabled = true;
  try {
    const r = await fetch(API_BASE + '/v1/strata/stop', { method: 'POST' });
    if (r.ok) {
      await refreshModels();
      await refreshEndpoints();
    } else if (msg) {
      msg.textContent = i18n('profile_error');
    }
  } catch (e) {
    if (msg) msg.textContent = i18n('profile_error');
  } finally {
    if (btn) btn.disabled = false;
  }
}

function setModelsTab(tab) {
  const expert = document.body.classList.contains('expert');
  if (tab === 'network' && !expert) tab = 'installed';
  if (tab !== 'installed' && tab !== 'discover' && tab !== 'network') tab = 'installed';
  activeModelsTab = tab;
  document.querySelectorAll('#modelsTabs .models-tab').forEach(btn => {
    const act = btn.dataset.mtab === tab;
    btn.classList.toggle('active', act);
    btn.setAttribute('aria-selected', act ? 'true' : 'false');
  });
  ['installed', 'discover', 'network'].forEach(t => {
    const panel = document.getElementById('mpanel-' + t);
    if (panel) panel.classList.toggle('hidden', t !== tab);
  });
}

function renderCatalogFromCache() {
  const grid = document.getElementById('catalogGrid');
  if (!grid) return;
  const list = catalogCache;
  const expert = document.body.classList.contains('expert');
    const kindLabel = k => {
      const map = { image: 'kind_image', video: 'kind_video', chat: 'kind_chat', omni: 'kind_omni' };
      return map[k] ? i18n(map[k]) : String(k || '');
    };
    const tierLabel = t => {
      if (t === 'Compact') return i18n('tier_compact');
      if (t === 'Balanced') return i18n('tier_balanced');
      return String(t || '');
    };
    // Group catalog entries by model family (1 card per model, variant switcher when >1)
    const groups = [];
    const groupMap = Object.create(null);
    list.forEach(m => {
      const fam = m.family || m.id;
      if (!groupMap[fam]) {
        groupMap[fam] = { family: fam, items: [] };
        groups.push(groupMap[fam]);
      }
      groupMap[fam].items.push(m);
    });
    const renderVariantInner = (g, m) => {
      const gib = m.estimated_bytes ? (m.estimated_bytes / (1024 * 1024 * 1024)).toFixed(1) + ' GiB' : '—';
      const req = Number(m.estimated_bytes) || 0;
      let fitsCls = 'hybrid';
      let fitsTxt = i18n('fit_hybrid');
      if (m.status === 'planned_phase4') {
        fitsCls = '';
        fitsTxt = i18n('st_coming_soon');
      } else if (m.fits_in_vram || (gpuSingleMaxBytes > 0 && req > 0 && req <= gpuSingleMaxBytes)) {
        fitsCls = 'completed';
        fitsTxt = i18n('fit_vram');
      } else if (gpuCount >= 2 && gpuTotalVramBytes > 0 && req > 0 && req <= gpuTotalVramBytes) {
        fitsCls = 'split';
        fitsTxt = i18n('fit_split');
      }
      const installed = m.status === 'installed' || m.status === 'active';
      const stTxt = installed ? i18n('cat_installed') : (m.status === 'planned_phase4' ? i18n('st_coming_soon') : i18n('cat_not_installed'));
      const metaLine = expert
        ? `${m.id} · ${m.quant || ''} · ${gib} · ${stTxt}`
        : `${kindLabel(m.kind)} · ${gib} · ${stTxt}`;
      const dlLabel = m.estimated_bytes ? `${i18n('cat_download')} · ${gib}` : i18n('cat_download');
      const switcher = g.items.length > 1
        ? `<div class="seg-switch" style="margin-top:10px" role="group" aria-label="${escapeHtml(g.family)}">${g.items.map(it => {
            const lbl = expert ? (it.quant || it.id) : (it.tier_label ? tierLabel(it.tier_label) : (it.quant || it.id));
            const act = it.id === m.id;
            return `<button type="button" class="seg-btn${act ? ' active' : ''}" data-cat-var="${escapeHtml(it.id)}" aria-pressed="${act ? 'true' : 'false'}">${escapeHtml(lbl)}</button>`;
          }).join('')}</div>`
        : '';
      const actions = installed ? '' : `<div style="margin-top:10px;display:flex;gap:8px;align-items:center;flex-wrap:wrap">
        <button type="button" class="pill-btn active" data-cat-dl="${escapeHtml(m.id)}">${escapeHtml(dlLabel)}</button>
        <button type="button" class="pill-btn expert-only" data-cat-imp="${escapeHtml(m.id)}">${escapeHtml(i18n('cat_import'))}</button>
        <span data-cat-msg="${escapeHtml(m.id)}" role="status" aria-live="polite" style="font-size:11px;color:var(--muted)"></span>
      </div>`;
      return `<div style="display:flex;justify-content:space-between;align-items:center;gap:8px">
          <h3>${escapeHtml(g.family)}</h3>
          <span class="badge ${fitsCls}">${escapeHtml(fitsTxt)}</span>
        </div>
        <div style="font-size:12px;color:var(--muted);margin-top:8px">${escapeHtml(metaLine)}</div>
        ${switcher}
        ${actions}`;
    };
    const bindCardEvents = (card, g) => {
      card.querySelectorAll('button[data-cat-var]').forEach(vbtn => {
        vbtn.addEventListener('click', () => {
          const picked = g.items.find(it => it.id === vbtn.dataset.catVar);
          if (!picked) return;
          card.innerHTML = renderVariantInner(g, picked);
          bindCardEvents(card, g);
        });
      });
      card.querySelectorAll('button[data-cat-dl]').forEach(btn => {
        btn.addEventListener('click', () => {
          const id = btn.dataset.catDl;
          const msg = card.querySelector(`span[data-cat-msg="${CSS.escape(id)}"]`);
          downloadCatalogModel(id, btn, msg);
        });
      });
      card.querySelectorAll('button[data-cat-imp]').forEach(btn => {
        btn.addEventListener('click', () => {
          const id = btn.dataset.catImp;
          const msg = card.querySelector(`span[data-cat-msg="${CSS.escape(id)}"]`);
          importCatalogModel(id, btn, msg);
        });
      });
    };
    grid.innerHTML = '';
    const q = (catalogQuery || '').trim().toLowerCase();
    const visibleGroups = groups.filter(g => {
      const matchesFilter = catalogFilter === 'all'
        || (catalogFilter === 'installed' && g.items.some(it => it.status === 'installed' || it.status === 'active'))
        || g.items.some(it => it.kind === catalogFilter);
      if (!matchesFilter) return false;
      if (!q) return true;
      return g.family.toLowerCase().includes(q)
        || g.items.some(it => (it.id || '').toLowerCase().includes(q)
          || (it.quant || '').toLowerCase().includes(q)
          || (it.kind || '').toLowerCase().includes(q));
    });
    if (!visibleGroups.length) {
      grid.innerHTML = `<div class="card" style="color:var(--muted);font-size:13px">${escapeHtml(i18n('cat_no_match'))}</div>`;
      return;
    }
    visibleGroups.forEach(g => {
      const def = g.items.find(it => it.status === 'installed' || it.status === 'active')
        || g.items.find(it => it.fits_in_vram)
        || g.items[0];
      const card = document.createElement('div');
      card.className = 'card';
      card.innerHTML = renderVariantInner(g, def);
      bindCardEvents(card, g);
      grid.appendChild(card);
    });
}

async function refreshCatalog() {
  con)FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW(st grid = document.getElementById('catalogGrid');
  if (!grid) return;
  try {
    const r = await fetch(API_BASE + '/v1/catalog');
    if (!r.ok) return;
    const data = await r.json();
    catalogCache = Array.isArray(data.data) ? data.data : [];
    renderCatalogFromCache();
    // Auto-resume polling for any in-progress catalog download jobs (survives page reload)
    try {
      const jr = await fetch(API_BASE + '/v1/jobs');
      if (jr.ok) {
        const jd = await jr.json();
        const jobs = Array.isArray(jd.jobs) ? jd.jobs : (Array.isArray(jd) ? jd : []);
        jobs.forEach(j => {
          if (!j || (j.status !== 'running' && j.status !== 'queued')) return;
          if (typeof j.model !== 'string' || !j.model.startsWith('download:')) return;
          const id = j.model.slice('download:'.length);
          const btn = grid.querySelector(`button[data-cat-dl="${CSS.escape(id)}"]`);
          const msg = grid.querySelector(`span[data-cat-msg="${CSS.escape(id)}"]`);
          if (!msg) return;
          if (btn) btn.disabled = true;
          msg.textContent = formatDownloadMessage(j.message);
          const resumePoll = async () => {
            try {
              const pr = await fetch(API_BASE + '/v1/jobs/' + encodeURIComponent(j.id));
              if (!pr.ok) return;
              const pj = await pr.json();
              if (pj.status === 'running' || pj.status === 'queued') {
                msg.textContent = formatDownloadMessage(pj.message);
                setTimeout(resumePoll, 1500);
              } else if (pj.status === 'completed') {
                msg.textContent = i18n('cat_download_done');
                await refreshModels();
              } else {
                msg.textContent = formatDownloadError(pj && pj.message);
                if (btn) btn.disabled = false;
              }
            } catch (e) {}
          };
          setTimeout(resumePoll, 1500);
        });
      }
    } catch (e) {}
  } catch (e) {}
}

function formatDownloadError(code) {
  const c = typeof code === 'string' ? code.trim() : '';
  if (c === 'hf_auth_required') return i18n('cat_dl_err_auth');
  if (c === 'network_error') return i18n('cat_dl_err_net');
  if (c === 'downloader_not_found' || c === 'hf_cli_not_found') return i18n('cat_dl_err_tool');
  if (c === 'download_cancelled') return i18n('cat_dl_err_cancel');
  return c ? `${i18n('cat_download_err')} (${c})` : i18n('cat_download_err');
}

function formatDownloadMessage(raw) {
  if (typeof raw !== 'string' || !raw.startsWith('downloading:')) return String(raw ?? '');
  const parts = raw.split(':');
  const cur = Number(parts[1] || 0);
  const tot = Number(parts[2] || 0);
  const mbps = Number(parts[3] || 0);
  const curGib = (cur / (1024 * 1024 * 1024)).toFixed(2);
  const speedTxt = mbps > 0 ? ` · ${mbps} Mo/s` : '';
  if (tot > 0) {
    const totGib = (tot / (1024 * 1024 * 1024)).toFixed(1);
    const pct = Math.min(99, Math.max(0, Math.round((cur / tot) * 100)));
    return `${i18n('cat_downloading')} ${curGib} / ${totGib} GiB (${pct}%)${speedTxt}`;
  }
  return `${i18n('cat_downloading')} ${curGib} GiB${speedTxt}`;
}

async function downloadCatalogModel(id, btn, msg) {
  if (btn) btn.disabled = true;
  if (msg) msg.textContent = i18n('cat_downloading');
  try {
    const r = await fetch(API_BASE + '/v1/models/download', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ id })
    });
    const body = await r.json().catch(() => ({}));
    if (!r.ok || !body.id) {
      const detail = (body && typeof body.error === 'string') ? ` (${body.error})` : '';
      if (msg) msg.textContent = i18n('cat_download_err') + detail;
      if (btn) btn.disabled = false;
      return;
    }
    const card = msg && msg.closest ? msg.closest('.cat-card, .model-card, .card') : null;
    let barWrap = card ? card.querySelector('.cat-dl-bar') : null;
    if (card && !barWrap) {
      barWrap = document.createElement('div');
      barWrap.className = 'cat-dl-bar';
      barWrap.style.cssText = 'height:4px;background:var(--surface,#1c2128);border-radius:999px;overflow:hidden;margin-top:8px;width:100%;';
      const fill = document.createElement('div');
      fill.className = 'cat-dl-fill';
      fill.style.cssText = 'height:100%;width:0%;background:var(--accent,#60a5fa);transition:width 0.4s ease;';
      barWrap.appendChild(fill);
      card.appendChild(barWrap);
    }
    const barFill = barWrap ? barWrap.querySelector('.cat-dl-fill') : null;
    const jobId = body.id;
    let failCount = 0;
    const MAX_FAILS = 5;
    const pollOnce = async () => {
      try {
        const jr = await fetch(API_BASE + '/v1/jobs/' + encodeURIComponent(jobId));
        if (!jr.ok) throw new Error('HTTP ' + jr.status);
        const j = await jr.json();
        failCount = 0;
        if (j.status === 'running' && typeof j.message === 'string' && j.message.startsWith('downloading:')) {
          const parts = j.message.split(':');
          const cur = Number(parts[1] || 0);
          const tot = Number(parts[2] || 0);
          const mbps = Number(parts[3] || 0);
          const curGib = (cur / (1024 * 1024 * 1024)).toFixed(2);
          const speedTxt = mbps > 0 ? ` · ${mbps} Mo/s` : '';
          if (tot > 0) {
            const totGib = (tot / (1024 * 1024 * 1024)).toFixed(1);
            const pct = Math.min(99, Math.max(0, Math.round((cur / tot) * 100)));
            if (msg) msg.textContent = `${i18n('cat_downloading')} ${curGib} / ${totGib} GiB (${pct}%)${speedTxt}`;
            if (barFill) barFill.style.width = `${pct}%`;
          } else {
            if (msg) msg.textContent = `${i18n('cat_downloading')} ${curGib} GiB${speedTxt}`;
          }
        }
        if (j.status === 'completed') {
          if (barFill) barFill.style.width = '100%';
          if (msg) msg.textContent = i18n('cat_download_done');
          await refreshModels();
          return;
        }
        if (j.status === 'failed' || j.status === 'rejected') {
          if (barWrap) barWrap.remove();
          if (msg) msg.textContent = formatDownloadError(j && j.message);
          if (btn) btn.disabled = false;
          return;
        }
      } catch (e) {
        failCount += 1;
        if (failCount >= MAX_FAILS) {
          if (barWrap) barWrap.remove();
          if (msg) msg.textContent = i18n('cat_download_err');
          if (btn) btn.disabled = false;
          return;
        }
      }
      setTimeout(pollOnce, 1500);
    };
    setTimeout(pollOnce, 1000);
  } catch (e) {
    if (msg) msg.textContent = i18n('cat_download_err');
    if (btn) btn.disabled = false;
  }
}

async function importCatalogModel(id, btn, msg) {
  let localPath = '';
  if (isTauriRuntime() && window.__TAURI__ && window.__TAURI__.core && typeof window.__TAURI__.core.invoke === 'function') {
    try {
      const picked = await window.__TAURI__.core.invoke('pick_model_file');
      localPath = typeof picked === 'string' ? picked : '';
    } catch (e) {
      localPath = window.prompt(i18n('cat_import_prompt'), '') || '';
    }
  } else {
    localPath = window.prompt(i18n('cat_import_prompt'), '') || '';
  }
  if (!localPath || !localPath.trim()) return;
  if (btn) btn.disabled = true;
  try {
    const r = await fetch(API_BASE + '/v1/models/import', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ id, path: localPath.trim() })
    });
    const body = await r.json().catch(() => ({}));
    if (r.ok) {
      if (msg) msg.textContent = i18n('cat_import_done');
      await refreshModels();
    } else {
      const detail = (body && typeof body.error === 'string') ? ` (${body.error})` : '';
      if (msg) msg.textContent = i18n('cat_import_err') + detail;
    }
  } catch (e) {
    if (msg) msg.textContent = i18n('cat_import_err');
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function connectStrata() {
  const btn = document.getElementById('strataConnectBtn');
  const msg = document.getElementById('strataActionMsg');
  if (btn) btn.disabled = true;
  if (msg) msg.textContent = i18n('strata_connecting');
  try {
    const r = await fetch(API_BASE + '/v1/strata/connect', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: '{}'
    });
    if (r.ok && r.status === 200) {
      await refreshModels();
      await refreshEndpoints();
    } else if (r.status === 503) {
      if (msg) msg.textContent = i18n('strata_desc_binary');
    } else {
      if (msg) msg.textContent = i18n('strata_not_found');
    }
  } catch (e) {
    if (msg) msg.textContent = i18n('strata_not_found');
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function refreshTasks() {
  try {
    const r = await fetch(API_BASE + '/v1/jobs');
    const data = await r.json();
    const body = document.getElementById('tasksBody');
    body.innerHTML = '';
    const jobs = Array.isArray(data.jobs) ? data.jobs : [];
    if (!jobs.length) {
      const tr = document.createElement('tr');
      const td = document.createElement('td');
      td.colSpan = 7;
      td.style.color = 'var(--muted)';
      td.textContent = 'No tasks yet.';
      tr.appendChild(td);
      body.appendChild(tr);
      return;
    }
    jobs.slice().reverse().forEach(j => {
      const tr = document.createElement('tr');
      const cells = [
        '#' + (j.id ?? ''),
        String(j.kind ?? ''),
        String(j.model_id ?? ''),
        String(j.gpu_index ?? ''),
      ];
      cells.forEach(val => {
        const td = document.createElement('td');
        td.textContent = val;
        tr.appendChild(td);
      });
      const tdStatus = document.createElement('td');
      const badge = document.createElement('span');
      const st = String(j.status ?? 'unknown');
      badge.className = 'badge ' + st.replace(/[^a-z_-]/gi, '');
      badge.textContent = st;
      tdStatus.appendChild(badge);
      tr.appendChild(tdStatus);

      const tdTime = document.createElement('td');
      const ms = Number(j.elapsed_ms);
      tdTime.textContent = (Number.isFinite(ms) && ms > 0) ? (ms / 1000).toFixed(2) + 's' : '—';
      tr.appendChild(tdTime);

      const tdMsg = document.createElement('td');
      tdMsg.textContent = formatDownloadMessage(j.message);
      tr.appendChild(tdMsg);

      body.appendChild(tr);
    });
  } catch (e) {}
}

/* --- Out-of-Sandbox Full-Duplex Voice Engine (Chat + Voice Duplex) --- */
function appendVoiceBubble(role, text, imageDataUrl = '') {
  const s = getOrCreateSession(text || 'Live Duplex');
  document.getElementById('hero').classList.add('hidden');
  document.getElementById('hintLine').classList.add('hidden');
  const stream = document.getElementById('stream');
  stream.classList.remove('hidden');
  document.getElementById('centerStage').classList.add('has-messages');

  if (role === 'user') {
    const record = { kind: 'chat', prompt: text || '[Photo]', reply: '' };
    if (imageDataUrl && imageDataUrl.length < 180000) record.image_preview = imageDataUrl;
    s.turns.push(record);
    chatVoice.activeTurnRecord = record;
    saveSessions();
    renderHistory();

    const turnEl = document.createElement('div');
    turnEl.className = 'turn';
    const u = document.createElement('div');
    u.className = 'bubble-user';
    if (imageDataUrl && imageDataUrl.startsWith('data:image/')) {
      const thumb = document.createElement('img');
      thumb.className = 'bubble-img';
      thumb.src = imageDataUrl;
      thumb.alt = 'Duplex photo';
      u.appendChild(thumb);
    }
    if (text) {
      const txtDiv = document.createElement('div');
      txtDiv.textContent = text;
      u.appendChild(txtDiv);
    }
    turnEl.appendChild(u);
    stream.appendChild(turnEl);
    stream.scrollTop = stream.scrollHeight;
    return u;
  }

  let turnEl = stream.lastElementChild;
  if (!turnEl || !turnEl.classList.contains('turn')) {
    turnEl = document.createE)FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW(lement('div');
    turnEl.className = 'turn';
    stream.appendChild(turnEl);
  }
  const b = document.createElement('div');
  b.className = 'bubble-bot';
  b.textContent = text;
  turnEl.appendChild(b);
  if (chatVoice.activeTurnRecord) {
    chatVoice.activeTurnRecord.reply = text;
    saveSessions();
  }
  stream.scrollTop = stream.scrollHeight;
  return b;
}

function cvFloat32ToB64(f32) {
  const bytes = new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength);
  let bin = '';
  for (let i = 0; i < bytes.length; i += 0x8000) {
    bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  }
  return btoa(bin);
}

function cvB64ToFloat32(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer, 0, Math.floor(bin.length / 4));
}

function cvResample16k(input, inRate) {
  if (inRate === 16000) return new Float32Array(input);
  const ratio = inRate / 16000;
  const out = new Float32Array(Math.max(1, Math.floor(input.length / ratio)));
  for (let i = 0; i < out.length; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    out[i] = (input[idx] || 0) + ((input[Math.min(idx + 1, input.length - 1)] || 0) - (input[idx] || 0)) * frac;
  }
  return out;
}

function cvPop16k(target) {
  const out = new Float32Array(target);
  if (chatVoice.micMuted || chatVoice.pcm16kLen === 0) {
    chatVoice.pcm16kQueue = [];
    chatVoice.pcm16kLen = 0;
    return out;
  }
  let off = 0;
  while (off < target && chatVoice.pcm16kQueue.length) {
    const h = chatVoice.pcm16kQueue[0];
    const need = target - off;
    if (h.length <= need) {
      out.set(h, off);
      off += h.length;
      chatVoice.pcm16kLen -= h.length;
      chatVoice.pcm16kQueue.shift();
    } else {
      out.set(h.subarray(0, need), off);
      chatVoice.pcm16kQueue[0] = h.subarray(need);
      chatVoice.pcm16kLen -= need;
      off += need;
    }
  }
  return out;
}

function saveCvPrefs() {
  try {
    const micSel = document.getElementById('cvMicSel');
    const spkSel = document.getElementById('cvSpkSel');
    const camSel = document.getElementById('cvCamSel');
    const langSel = document.getElementById('cvLangSel');
    localStorage.setItem(CV_STORAGE_KEY, JSON.stringify({
      mic: micSel ? micSel.value : '',
      spk: spkSel ? spkSel.value : '',
      cam: camSel ? camSel.value : '',
      camExplicitDefault: !!chatVoice.camExplicitDefault,
      defaultCam: chatVoice.defaultCam || '',
      lang: langSel ? langSel.value : 'fr'
    }));
  } catch (e) {}
}

async function refreshCvMediaDevices() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
  try {
    const devs = await navigator.mediaDevices.enumerateDevices();
    chatVoice.mediaDevices = Array.isArray(devs) ? devs : [];
    const micSel = document.getElementById('cvMicSel');
    const spkSel = document.getElementById('cvSpkSel');
    const camSel = document.getElementById('cvCamSel');
    const langSel = document.getElementById('cvLangSel');
    if (!micSel || !spkSel) return;
    let saved = {};
    try { saved = JSON.parse(localStorage.getItem(CV_STORAGE_KEY) || '{}'); } catch (e) {}
    if (typeof saved.defaultCam === 'string' && !chatVoice.defaultCam) {
      chatVoice.defaultCam = saved.defaultCam;
    }
    if (saved.camExplicitDefault === true && (!camSel || !camSel.value)) {
      chatVoice.camExplicitDefault = true;
    }
    const prevM = micSel.value || saved.mic || '';
    const prevS = spkSel.value || saved.spk || '';
    const prevLiveCam = (camSel && camSel.value) ? camSel.value : '';
    if (langSel) langSel.value = saved.lang || (['fr', 'en', 'es'].includes(currentLang) ? currentLang : 'en');
    micSel.innerHTML = '';
    spkSel.innerHTML = '';
    const defMic = document.createElement('option');
    defMic.value = '';
    defMic.textContent = i18n('voice_sys_mic');
    micSel.appendChild(defMic);
    const defSpk = document.createElement('option');
    defSpk.value = '';
    defSpk.textContent = i18n('voice_sys_headset');
    spkSel.appendChild(defSpk);
    if (camSel) {
      camSel.innerHTML = '';
      const defCam = document.createElement('option');
      defCam.value = '';
      defCam.textContent = i18n('voice_sys_cam');
      camSel.appendChild(defCam);
    }
    let idxM = 0;
    let idxS = 0;
    let idxC = 0;
    for (const d of chatVoice.mediaDevices) {
      if (!d.deviceId) continue;
      const opt = document.createElement('option');
      opt.value = d.deviceId;
      if (d.kind === 'audioinput') {
        idxM++;
        opt.textContent = d.label || (i18n('voice_mic') + ' ' + idxM);
        micSel.appendChild(opt);
      } else if (d.kind === 'audiooutput') {
        idxS++;
        opt.textContent = d.label || (i18n('voice_headset') + ' ' + idxS);
        spkSel.appendChild(opt);
      } else if (d.kind === 'videoinput' && camSel) {
        idxC++;
        const baseLbl = d.label || (i18n('voice_camera') + ' ' + idxC);
        opt.textContent = (chatVoice.defaultCam && d.deviceId === chatVoice.defaultCam)
          ? (baseLbl + ' \u2605')
          : baseLbl;
        camSel.appendChild(opt);
      }
    }
    const selectFirstValid = (sel, candidates) => {
      if (!sel) return;
      const vals = new Set(Array.from(sel.options).map(o => o.value));
      for (const c of candidates) {
        if (c && vals.has(c)) {
          sel.value = c;
          return;
        }
      }
      sel.value = '';
    };
    selectFirstValid(micSel, [prevM]);
    selectFirstValid(spkSel, [prevS]);
    if (camSel) {
      if (chatVoice.camExplicitDefault) {
        camSel.value = '';
      } else {
        selectFirstValid(camSel, [prevLiveCam, chatVoice.defaultCam, saved.cam]);
      }
    }
    if (cvQuickMode) {
      renderQuickPicker();
      positionQuickPicker();
    }
  } catch (e) {}
}

function drawVideoContain(ctx, video, dx, dy, dw, dh) {
  const vw = video.videoWidth || 1;
  const vh = video.videoHeight || 1;
  const scale = Math.min(dw / vw, dh / vh);
  const w = Math.max(1, Math.round(vw * scale));
  const h = Math.max(1, Math.round(vh * scale));
  const x = dx + Math.round((dw - w) * 0.5);
  const y = dy + Math.round((dh - h) * 0.5);
  ctx.drawImage(video, x, y, w, h);
}

function drawVideoCoverRounded(ctx, video, x, y, w, h, r) {
  const vw = video.videoWidth || 1;
  const vh = video.videoHeight || 1;
  const scale = Math.max(w / vw, h / vh);
  const sw = w / scale;
  const sh = h / scale;
  const sx = Math.max(0, (vw - sw) * 0.5);
  const sy = Math.max(0, (vh - sh) * 0.5);
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
  ctx.clip();
  ctx.drawImage(video, sx, sy, sw, sh, x, y, w, h);
  ctx.restore();
  ctx.save();
  ctx.strokeStyle = 'rgba(56, 189, 248, 0.72)';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
  ctx.stroke();
  ctx.restore();
}

function captureCompositeVisualFrameDataUrl(maxW = 768, maxH = 432, quality = 0.72) {
  const scr = document.getElementById('cvScreenPreview');
  const cam = document.getElementById('cvVideoPreview');
  const canvas = document.getElementById('cvCanvas');
  if (!canvas) return '';
  const hasScr = !!(chatVoice.screenActive && scr && scr.readyState >= 2 && scr.videoWidth > 0);
  const hasCam = !!(chatVoice.camActive && cam && cam.readyState >= 2 && cam.videoWidth > 0);
  if (!hasScr && !hasCam) return '';

  // Single fixed-resolution 16:9 canvas keeps MiniCPM-o 5.5 video_frames[] resolution constant across screen/cam/PiP switches
  const w = Math.max(16, Math.round(maxW));
  const h = Math.max(16, Math.round(maxH));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#0c0e11';
  ctx.fillRect(0, 0, w, h);

  if (hasScr) {
    drawVideoContain(ctx, scr, 0, 0, w, h);
    if (hasCam) {
      const pipW = Math.round(w * 0.22);
      const pipH = Math.round(pipW * 9 / 16);
      const margin = Math.max(8, Math.round(w * 0.015));
      drawVideoCoverRounded(ctx, cam, w - pipW - margin, h - pipH - margin, pipW, pipH, 8);
    }
  } else {
    drawVideoContain(ctx, cam, 0, 0, w, h);
  }
  return canvas.toDataURL('image/jpeg', quality);
}

function captureWebcamFrameDataUrl(maxW = 768, quality = 0.72) {
  return captureCompositeVisualFrameDataUrl(maxW, Math.round(maxW * 9 / 16), quality);
}

function stripDataUrlBase64(dataUrl) {
  if (typeof dataUrl !== 'string') return '';
  const idx = dataUrl.indexOf(';base64,');
  return idx >= 0 ? dataUrl.slice(idx + 8) : dataUrl;
}

function maybeSendClearFrameIfNoVisual() {
  if (chatVoice.camActive || chatVoice.screenActive) return;
  if (chatVoice.active && chatVoice.ready && chatVoice.modelFamily === 'felsic-local-duplex' &&
      chatVoice.ws && chatVoice.ws.readyState === WebSocket.OPEN) {
    try {
      const silence = cvFloat32ToB64(new Float32Array(1600));
      chatVoice.ws.send(JSON.stringify({
        type: 'input.append',
        input: { input_id: 'cv_clear_' + (++chatVoice.unitSeq), sample_rate: 16000, audio: silence, clear_frame: true }
      }));
    } catch (e) {}
  }
}

async function acquireCamStream(camId) {
  const base = { width: { ideal: 640 }, height: { ideal: 360 } };
  if (camId) {
    try {
      return await navigator.mediaDevices.getUserMedia({
        video: { ...base, deviceId: { exact: camId } },
        audio: false
      });
    } catch (err) {
      if (err && (err.name === 'OverconstrainedError' || err.name === 'NotFoundError')) {
        return await navigator.mediaDevices.getUserMedia({ video: base, audio: false });
      }
      throw err;
    }
  }
  return await navigator.mediaDevices.getUserMedia({ video: base, audio: false });
}

async function startWebcam() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    const msg = 'Webcam API unavailable in this browser.';
    if (cvPopoverOpen) showCvPopStatus(msg, true);
    else showCvNotice(msg);
    return;
  }
  stopWebcam(true);
  const gen = ++chatVoice.camSessionGen;
  const camSel = document.getElementById('cvCamSel');
  const camId = chatVoice.camExplicitDefault ? '' : ((camSel && camSel.value) || chatVoice.defaultCam || '');
  let stream = null;
  try {
    stream = await acquireCamStream(camId);
    if (gen !== chatVoice.camSessionGen || taskMode !== 'chat') {
      try { stream.getTracks().forEach(t => t.stop()); } catch (e) {}
      return;
    }
    chatVoice.camStream = stream;
    const vTrack = stream.getVideoTracks()[0];
    if (vTrack) {
      vTrack.addEventListener('ended', () => {
        if (gen === chatVoice.camSessionGen) stopWebcam(false);
      });
    }
    const video = document.getElementById('cvVideoPreview');
    if (video) {
      video.srcObject = chatVoice.camStream;
      await video.play().catch(() => {});
    }
    if (gen !== chatVoice.camSessionGen || taskMode !== 'chat') {
      try { stream.getTracks().forEach(t => t.stop()); } catch (e) {}
      if (chatVoice.camStream === stream) chatVoice.camStream = null;
      return;
    }
    chatVoice.camActive = true;
    chatVoice.lastFrameSentAt = 0;
    await refreshCvMediaDevices();
    if (gen !== chatVoice.camSessionGen || taskMode !== 'chat') return;
    updateWe)FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW(bcamUi();
    if (cvPopoverOpen && !chatVoice.active) showCvPopStatus(i18n('voice_cam_preview'));
  } catch (e) {
    if (gen !== chatVoice.camSessionGen) {
      if (stream) try { stream.getTracks().forEach(t => t.stop()); } catch (err) {}
      return;
    }
    const msg = i18n('voice_err_cam') + ' ' + (e && e.message ? e.message : String(e));
    stopWebcam(false);
    if (cvPopoverOpen) showCvPopStatus(msg, true);
    else showCvNotice(msg);
  }
}

function stopWebcam(silent = false) {
  chatVoice.camSessionGen++;
  if (chatVoice.camStream) {
    try { chatVoice.camStream.getTracks().forEach(t => t.stop()); } catch (e) {}
    chatVoice.camStream = null;
  }
  const video = document.getElementById('cvVideoPreview');
  if (video) video.srcObject = null;
  chatVoice.camActive = false;
  if (!silent) showCvPopStatus('');
  if (!silent) maybeSendClearFrameIfNoVisual();
  updateWebcamUi();
}

function toggleWebcam() {
  if (chatVoice.camActive) stopWebcam();
  else startWebcam();
}

async function startScreenShare() {
  if (!navigator.mediaDevices || typeof navigator.mediaDevices.getDisplayMedia !== 'function') {
    showCvNotice(i18n('voice_screen_unavail'));
    return;
  }
  clearCvNotice();
  setQuickPicker('');
  setCvPopoverOpen(false);
  if (taskMode !== 'chat') setTaskMode('chat');

  const gen = ++chatVoice.screenSessionGen;
  let stream = null;
  try {
    stream = await navigator.mediaDevices.getDisplayMedia({
      video: { frameRate: { ideal: 5, max: 15 } },
      audio: false
    });
    if (gen !== chatVoice.screenSessionGen || taskMode !== 'chat') {
      try { stream.getTracks().forEach(t => t.stop()); } catch (e) {}
      return;
    }
    if (chatVoice.screenStream) {
      try { chatVoice.screenStream.getTracks().forEach(t => t.stop()); } catch (e) {}
    }
    chatVoice.screenStream = stream;
    const vTrack = stream.getVideoTracks()[0];
    if (vTrack) {
      vTrack.addEventListener('ended', () => {
        if (gen === chatVoice.screenSessionGen) stopScreenShare(false);
      });
    }
    const scrVid = document.getElementById('cvScreenPreview');
    if (scrVid) {
      scrVid.srcObject = stream;
      await scrVid.play().catch(() => {});
    }
    if (gen !== chatVoice.screenSessionGen || taskMode !== 'chat') {
      try { stream.getTracks().forEach(t => t.stop()); } catch (e) {}
      if (chatVoice.screenStream === stream) chatVoice.screenStream = null;
      return;
    }
    chatVoice.screenActive = true;
    chatVoice.lastFrameSentAt = 0;
    if (!chatVoice.active) startChatVoice();
    showScreenOverlay();
    syncLiveChrome();
  } catch (e) {
    if (gen !== chatVoice.screenSessionGen) {
      if (stream) try { stream.getTracks().forEach(t => t.stop()); } catch (err) {}
      return;
    }
    if (e && (e.name === 'NotAllowedError' || e.name === 'AbortError')) return;
    showCvNotice(i18n('voice_err_screen') + ' ' + (e && e.message ? e.message : String(e)));
  }
}

function stopScreenShare(silent = false) {
  chatVoice.screenSessionGen++;
  if (chatVoice.screenStream) {
    try { chatVoice.screenStream.getTracks().forEach(t => t.stop()); } catch (e) {}
    chatVoice.screenStream = null;
  }
  const scrVid = document.getElementById('cvScreenPreview');
  if (scrVid) scrVid.srcObject = null;
  chatVoice.screenActive = false;
  hideScreenOverlay();
  if (!silent) maybeSendClearFrameIfNoVisual();
  syncLiveChrome();
}

function toggleScreenShare() {
  if (chatVoice.screenActive) stopScreenShare(false);
  else startScreenShare();
}

function stopAllActiveVideoSources() {
  if (chatVoice.screenActive) stopScreenShare(false);
  if (chatVoice.camActive) stopWebcam(false);
}

function toggleWebcamPreviewFromPopover() {
  if (taskMode !== 'chat') setTaskMode('chat', { keepPopover: true });
  toggleWebcam();
}

function updateWebcamUi() {
  syncLiveChrome();
}

function dataUrlToJpegBase64(dataUrl, onReady, onError) {
  if (typeof dataUrl !== 'string' || !dataUrl) {
    if (onError) onError('Invalid image payload.');
    return;
  }
  const img = new Image();
  img.onload = () => {
    try {
      const maxDim = 960;
      let w = img.naturalWidth || 960;
      let h = img.naturalHeight || 540;
      if (w > maxDim || h > maxDim) {
        const sc = maxDim / Math.max(w, h);
        w = Math.max(1, Math.round(w * sc));
        h = Math.max(1, Math.round(h * sc));
      }
      const c = document.createElement('canvas');
      c.width = w;
      c.height = h;
      const ctx = c.getContext('2d');
      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, w, h);
      ctx.drawImage(img, 0, 0, w, h);
      onReady(stripDataUrlBase64(c.toDataURL('image/jpeg', 0.85)));
    } catch (e) {
      if (onError) onError('Failed to encode photo as JPEG.');
    }
  };
  img.onerror = () => {
    if (onError) onError('Could not decode photo.');
  };
  img.src = dataUrl;
}

function sendLiveDuplexTextAndPhoto(text, dataUrl) {
  if (!chatVoice.active || !chatVoice.ready || !chatVoice.ws || chatVoice.ws.readyState !== WebSocket.OPEN) return;
  // Official MiniCPM-o 5.5 WS (/backend) full-duplex consumes 16kHz audio + JPEG video_frames[] (no inp.image/inp.text)
  if (chatVoice.modelFamily !== 'felsic-local-duplex') {
    if (dataUrl) {
      const sendGen = chatVoice.voiceSessionGen;
      const seq = ++chatVoice.photoSeq;
      dataUrlToJpegBase64(
        dataUrl,
        (b64) => {
          if (sendGen !== chatVoice.voiceSessionGen || seq !== chatVoice.photoSeq || !chatVoice.active) return;
          chatVoice.activeBotBubble = null;
          chatVoice.displayLocked = false;
          appendVoiceBubble('user', '[Photo]', dataUrl);
          chatVoice.pendingPhotoFrameB64 = b64;
          chatVoice.pendingForceListen = true;
          const lbl = document.getElementById('cvStateLabel');
          if (lbl) lbl.textContent = i18n('voice_photo_sent');
          if (text) {
            showCvNotice('Photo sent to MiniCPM-o 5.5 Live Duplex. Speak your question aloud into the mic.');
          }
        },
        (errMsg) => {
          if (sendGen !== chatVoice.voiceSessionGen || !chatVoice.active) return;
          showCvNotice(errMsg);
        }
      );
    } else if (text) {
      showCvNotice('MiniCPM-o 5.5 Live Duplex accepts live microphone voice, photos and webcam frames.');
    }
    return;
  }
  const inp = {
    input_id: 'cv_tx_' + (++chatVoice.unitSeq),
    sample_rate: 16000,
    audio: cvFloat32ToB64(new Float32Array(1600))
  };
  if (dataUrl) {
    inp.image = dataUrl;
  }
  if (text) {
    inp.text = text;
    chatVoice.pendingPhotoForTranscript = dataUrl || '';
  } else if (dataUrl) {
    chatVoice.activeBotBubble = null;
    chatVoice.displayLocked = false;
    appendVoiceBubble('user', '[Photo]', dataUrl);
    const lbl = document.getElementById('cvStateLabel');
    if (lbl) lbl.textContent = i18n('voice_photo_sent');
  }
  chatVoice.ws.send(JSON.stringify({ type: 'input.append', input: inp }));
}

function snapWebcamPhoto() {
  const dataUrl = captureCompositeVisualFrameDataUrl(960, 540, 0.85);
  if (!dataUrl) return;
  if (chatVoice.active && chatVoice.ready && chatVoice.ws && chatVoice.ws.readyState === WebSocket.OPEN) {
    sendLiveDuplexTextAndPhoto('', dataUrl);
  } else {
    pendingImage = { name: chatVoice.screenActive ? 'screen-snap.jpg' : 'webcam-snap.jpg', type: 'image/jpeg', dataUrl };
    renderAttachPreview();
  }
}

async function ensureCvHeadset() {
  if (!chatVoice.spkCtx || chatVoice.spkCtx.state === 'closed') {
    const AC = window.AudioContext || window.webkitAudioContext;
    chatVoice.spkCtx = new AC({ sampleRate: 24000 });
    chatVoice.spkGain = chatVoice.spkCtx.createGain();
    chatVoice.spkGain.gain.value = 1.0;
    chatVoice.spkGain.connect(chatVoice.spkCtx.destination);
    chatVoice.nextPlayTime = 0;
  }
  if (chatVoice.spkCtx.state === 'suspended') await chatVoice.spkCtx.resume();
  const spkSel = document.getElementById('cvSpkSel');
  const spkId = spkSel ? spkSel.value : '';
  if (typeof chatVoice.spkCtx.setSinkId === 'function') {
    try {
      await chatVoice.spkCtx.setSinkId(spkId || '');
    } catch (e) {
      if (spkId) {
        try { await chatVoice.spkCtx.setSinkId(''); } catch (err) {}
      }
    }
  }
}

async function onCvSpkChange() {
  saveCvPrefs();
  if (chatVoice.spkCtx) await ensureCvHeadset();
}

async function testCvHeadset() {
  try {
    await ensureCvHeadset();
    const now = chatVoice.spkCtx.currentTime;
    const osc = chatVoice.spkCtx.createOscillator();
    const g = chatVoice.spkCtx.createGain();
    osc.frequency.setValueAtTime(523.25, now);
    osc.frequency.setValueAtTime(659.25, now + 0.12);
    g.gain.setValueAtTime(0.18, now);
    g.gain.exponentialRampToValueAtTime(0.001, now + 0.30);
    osc.connect(g);
    g.connect(chatVoice.spkGain);
    osc.start(now);
    osc.stop(now + 0.32);
    const okMsg = i18n('voice_chime_ok');
    showCvPopStatus(okMsg);
    if (cvQuickMode === 'audio') {
      chatVoice.quickStatusMsg = okMsg;
      chatVoice.quickStatusErr = false;
      renderQuickPicker('audio:test');
    }
    if (chatVoice.active) {
      const lbl = document.getElementById('cvStateLabel');
      if (lbl) lbl.textContent = okMsg;
    }
  } catch (e) {
    const errMsg = 'Audio error: ' + e.message;
    showCvPopStatus(errMsg, true);
    if (cvQuickMode === 'audio') {
      chatVoice.quickStatusMsg = errMsg;
      chatVoice.quickStatusErr = true;
      renderQuickPicker('audio:test');
    }
  }
}

function flushCvAudio() {
  if (!chatVoice.spkCtx || !chatVoice.spkGain) return;
  const now = chatVoice.spkCtx.currentTime;
  for (const s of Array.from(chatVoice.activeSources)) {
    try { s.stop(now + 0.015); } catch (e) {}
  }
  chatVoice.activeSources.clear();
  chatVoice.nextPlayTime = 0;
  chatVoice.aiSpeaking = false;
  syncLiveChrome(false);
}

function scheduleCvPcm(f32, sr = 24000) {
  if (!f32 || !f32.length || !chatVoice.spkCtx) return;
  const buf = chatVoice.spkCtx.createBuffer(1, f32.length, sr);
  buf.getChannelData(0).set(f32);
  const src = chatVoice.spkCtx.createBufferSource();
  src.buffer = buf;
  src.connect(chatVoice.spkGain);
  const startAt = Math.max(chatVoice.spkCtx.currentTime + 0.02, chatVoice.nextPlayTime);
  chatVoice.nextPlayTime = startAt + buf.duration;
  chatVoice.activeSources.add(src);
  chatVoice.aiSpeaking = true;
  syncLiveChrome(false);
  src.onended = () => {
    chatVoice.activeSources.delete(src);
    if (chatVoice.activeSources.size === 0) {
      chatVoice.aiSpeaking = false;
      syncLiveChrome(false);
    }
  };
  src.start(startAt);
}

function isBargeInSuppressed() {
  if (!chatVoice.suppressActive) return false;
  if (chatVoice.suppressDeadline > 0 && Date.now() > chatVoice.suppressDeadline) {
    clearBargeInSuppression();
    return false;
  }
  return true;
}

function clearBargeInSuppression() {
  chatVoice.suppressActive = false;
  chatVoice.suppressTargetInputId = '';
  chatVoice.suppressPendingCommits = 0;
  chatVoice.suppressDeadline = 0;
}

function interruptChatVoice(source = 'user') {
  flushCvAudio();
  chatVoice.activeBotBubble = null;
  chatVoice.displayLocked = false;
  chatVoice.vadMs = 0;
  chatVoice.pcm16kQueue = chatVoice.pcm16kQueue.slice(-1);
  chatVoice.pcm16kLen = chatVoice.pcm16kQueue[0] ? chatVoice.pcm16kQueue[0].length : 0;
  chatVoice.interruptedUntil = Date.now() + 1400;
  if (chatVoice.interruptedTimer) clearTimeout(chatVoice.interruptedTimer);
  chatVoice.interruptedTimer = setTimeout(() => {
    chatVoice.interruptedTimer = null;
    if (chatVoice.active) syncLiveChrome();
  }, 1450);

  const wsOpen = !!(chatVoice.active && chatVoice.ready && chatVoice.ws && chatVoice.ws.readyState === WebSocket.OPEN);
  if (wsOpen) {
    chatVoice.suppressActive = true;
    chatVoice.suppressDeadline = Date.now() + 2500;
    if (chatVoice.modelFamily === 'felsic-local-duplex') {
      // Bridge handles input.interrupt immediately; do not queue a delayed duplicate force_listen
      chatVoice.pendingForceListen = )FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW(false;
      chatVoice.suppressTargetInputId = '';
      chatVoice.suppressPendingCommits = Math.max(1, chatVoice.inFlightCount + 1);
      try { chatVoice.ws.send(JSON.stringify({ type: 'input.interrupt', source })); } catch (e) {}
    } else {
      // MiniCPM-o 5.5 barge-in: send immediate force_listen unit (llama-omni-server rejects output_audio_buffer.clear).
      const forceInputId = 'cv_' + (++chatVoice.unitSeq);
      chatVoice.pendingForceListen = false;
      chatVoice.inFlightCount++;
      chatVoice.inFlightSince = Date.now();
      chatVoice.suppressTargetInputId = forceInputId;
      chatVoice.suppressPendingCommits = chatVoice.inFlightCount;
      try {
        chatVoice.ws.send(JSON.stringify({
          type: 'input.append',
          input: {
            input_id: forceInputId,
            sample_rate: 16000,
            audio: cvFloat32ToB64(new Float32Array(1600)),
            force_listen: true
          }
        }));
      } catch (e) {}
    }
  } else {
    chatVoice.pendingForceListen = true;
  }
  setOverlayCaption(i18n('voice_interrupted'));
  syncLiveChrome();
}

function toggleChatVoiceCfg() {
  if (!cvPopoverOpen) setQuickPicker('');
  setCvPopoverOpen(!cvPopoverOpen);
}

function getCvBridgeCfg() {
  const fastEp = selectedChatEndpoint();
  const heavySel = document.getElementById('cvHeavySel');
  const heavyId = heavySel ? heavySel.value : '';
  const heavyEp = heavyId ? (endpointsCache.find(e => e.id === heavyId) || null) : null;
  const langSel = document.getElementById('cvLangSel');
  const localMdl = localSelectedChatModel();
  return {
    chat_only: true,
    fast_url: fastEp ? fastEp.url : (modelState.agnes ? '' : 'http://127.0.0.1:8081'),
    fast_model: fastEp ? (fastEp.default_model || localMdl) : (modelState.agnes ? 'agnes-3.1-flash' : localMdl),
    heavy_url: heavyEp ? heavyEp.url : '',
    heavy_model: heavyEp ? (heavyEp.default_model || '') : '',
    language: (langSel && langSel.value) ? langSel.value : currentLang
  };
}

function pushCvConfig() {
  saveCvPrefs();
  if (chatVoice.active && chatVoice.ready && chatVoice.modelFamily === 'felsic-local-duplex' &&
      chatVoice.ws && chatVoice.ws.readyState === WebSocket.OPEN) {
    chatVoice.ws.send(JSON.stringify({ type: 'session.update_config', payload: getCvBridgeCfg() }));
  }
}

function toggleChatMute() {
  chatVoice.micMuted = !chatVoice.micMuted;
  syncLiveChrome();
}

function toggleChatVoice() {
  if (chatVoice.active) stopChatVoice('user');
  else startChatVoice();
}

async function acquireMicStream(micId) {
  const base = {
    channelCount: 1,
    echoCancellation: true,
    noiseSuppression: true,
    autoGainControl: true
  };
  if (micId) {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { ...base, deviceId: { exact: micId } }
      });
      return { stream, fellBack: false };
    } catch (err) {
      if (err && (err.name === 'OverconstrainedError' || err.name === 'NotFoundError')) {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: base });
        return { stream, fellBack: true };
      }
      throw err;
    }
  }
  const stream = await navigator.mediaDevices.getUserMedia({ audio: base });
  return { stream, fellBack: false };
}

function syncMicSelectToStream(stream) {
  const micSel = document.getElementById('cvMicSel');
  if (!micSel) return;
  const track = stream && stream.getAudioTracks()[0];
  const devId = (track && track.readyState === 'live' && track.getSettings && track.getSettings().deviceId) || '';
  const hasOpt = devId && Array.from(micSel.options).some(o => o.value === devId);
  micSel.value = hasOpt ? devId : '';
  saveCvPrefs();
}

function bindMicTrackEnded(stream, gen) {
  const aTrack = stream && stream.getAudioTracks()[0];
  if (!aTrack) return;
  const onEnded = () => {
    if (gen !== chatVoice.voiceSessionGen || !chatVoice.active || chatVoice.micStream !== stream) return;
    const now = Date.now();
    chatVoice.micAutoSwapTimes = (chatVoice.micAutoSwapTimes || []).filter(t => now - t < 5000);
    if (chatVoice.micAutoSwapTimes.length >= 3) {
      showCvNotice(i18n('voice_err_mic_switch') + ' ' + i18n('voice_err_mic_unstable'));
      return;
    }
    chatVoice.micAutoSwapTimes.push(now);
    const micSel = document.getElementById('cvMicSel');
    if (micSel) micSel.value = '';
    saveCvPrefs();
    hotSwapMicStream();
  };
  if (aTrack.readyState === 'ended') {
    onEnded();
  } else {
    aTrack.addEventListener('ended', onEnded, { once: true });
  }
}

async function hotSwapMicStream() {
  if (!chatVoice.active || !chatVoice.micCtx || !chatVoice.micNode) return;
  const gen = chatVoice.voiceSessionGen;
  const swapGen = ++chatVoice.micSwapGen;
  const micSel = document.getElementById('cvMicSel');
  const micId = micSel ? micSel.value : '';
  let nextStream = null;
  try {
    const acquired = await acquireMicStream(micId);
    nextStream = acquired.stream;
    if (gen !== chatVoice.voiceSessionGen || swapGen !== chatVoice.micSwapGen ||
        !chatVoice.active || !chatVoice.micCtx || !chatVoice.micNode) {
      try { nextStream.getTracks().forEach(t => t.stop()); } catch (e) {}
      return;
    }
    const nextSource = chatVoice.micCtx.createMediaStreamSource(nextStream);
    nextSource.connect(chatVoice.micNode);
    const prevSource = chatVoice.micSource;
    const prevStream = chatVoice.micStream;
    chatVoice.micStream = nextStream;
    chatVoice.micSource = nextSource;
    bindMicTrackEnded(nextStream, gen);
    try { if (prevSource) prevSource.disconnect(); } catch (e) {}
    try { if (prevStream) prevStream.getTracks().forEach(t => t.stop()); } catch (e) {}
    if (acquired.fellBack && micSel) {
      micSel.value = '';
      saveCvPrefs();
    }
    await refreshCvMediaDevices();
    if (acquired.fellBack && gen === chatVoice.voiceSessionGen && swapGen === chatVoice.micSwapGen && chatVoice.active) {
      syncMicSelectToStream(nextStream);
      if (cvQuickMode) renderQuickPicker();
    }
  } catch (e) {
    if (nextStream && chatVoice.micStream !== nextStream) {
      try { nextStream.getTracks().forEach(t => t.stop()); } catch (err) {}
    }
    if (gen === chatVoice.voiceSessionGen && swapGen === chatVoice.micSwapGen && chatVoice.active) {
      await refreshCvMediaDevices();
      if (gen !== chatVoice.voiceSessionGen || swapGen !== chatVoice.micSwapGen || !chatVoice.active) return;
      syncMicSelectToStream(chatVoice.micStream);
      if (cvQuickMode) renderQuickPicker();
      showCvNotice(i18n('voice_err_mic_switch') + ' ' + (e && e.message ? e.message : String(e)));
    }
  }
}

function updateEqBars(eqEl, level) {
  if (!eqEl) return;
  const bars = eqEl.children;
  const now = Date.now();
  for (let i = 0; i < bars.length; i++) {
    bars[i].style.height = Math.max(3, Math.round(3 + level * 11 * (0.5 + 0.5 * Math.sin(now * 0.012 + i)))) + 'px';
  }
}

async function startChatVoice() {
  if (chatVoice.active) return;
  clearCvNotice();
  const gen = ++chatVoice.voiceSessionGen;
  const wsIn = document.getElementById('cvWsUrl');
  const rawWsUrl = ((wsIn && wsIn.value) || '').trim() || getDefaultProxyWsUrl();
  const wsUrl = resolveConnectWsUrl(rawWsUrl);
  if (wsIn && !wsIn.value) wsIn.value = rawWsUrl;
  chatVoice.active = true;
  chatVoice.ready = false;
  chatVoice.modelFamily = '';
  chatVoice.unitSeq = 0;
  chatVoice.inFlightCount = 0;
  chatVoice.lastAckedInputId = '';
  chatVoice.inFlightSince = 0;
  chatVoice.pendingForceListen = false;
  clearBargeInSuppression();
  chatVoice.interruptedUntil = 0;
  if (chatVoice.interruptedTimer) { clearTimeout(chatVoice.interruptedTimer); chatVoice.interruptedTimer = null; }
  chatVoice.micMuted = false;
  chatVoice.micAutoSwapTimes = [];
  chatVoice.aiSpeaking = false;
  chatVoice.activeBotBubble = null;
  chatVoice.activeTurnRecord = null;
  chatVoice.displayLocked = false;
  chatVoice.pendingPhotoForTranscript = '';
  chatVoice.pendingPhotoFrameB64 = '';
  chatVoice.overlayCaption = '';
  chatVoice.overlayCaptionAt = 0;
  chatVoice.photoSeq++;
  syncLiveChrome();

  let localStream = null;
  let localCtx = null;
  try {
    await ensureCvHeadset();
    if (gen !== chatVoice.voiceSessionGen || !chatVoice.active || taskMode !== 'chat') return;
    const micSel = document.getElementById('cvMicSel');
    const micId = micSel ? micSel.value : '';
    const acquired = await acquireMicStream(micId);
    localStream = acquired.stream;
    if (gen !== chatVoice.voiceSessionGen || !chatVoice.active || taskMode !== 'chat') {
      try { localStream.getTracks().forEach(t => t.stop()); } catch (e) {}
      return;
    }
    chatVoice.micStream = localStream;
    if (acquired.fellBack && micSel) {
      micSel.value = '';
      saveCvPrefs();
    }
    await refreshCvMediaDevices();
    if (gen !== chatVoice.voiceSessionGen || !chatVoice.active || taskMode !== 'chat') {
      try { localStream.getTracks().forEach(t => t.stop()); } catch (e) {}
      if (chatVoice.micStream === localStream) chatVoice.micStream = null;
      return;
    }
    if (acquired.fellBack) {
      syncMicSelectToStream(localStream);
      if (cvQuickMode) renderQuickPicker();
    }
    const AC = window.AudioContext || window.webkitAudioContext;
    localCtx = new AC();
    if (localCtx.state === 'suspended') await localCtx.resume();
    if (gen !== chatVoice.voiceSessionGen || !chatVoice.active || taskMode !== 'chat') {
      try { localStream.getTracks().forEach(t => t.stop()); } catch (e) {}
      try { if (localCtx.state !== 'closed') localCtx.close(); } catch (e) {}
      if (chatVoice.micStream === localStream) chatVoice.micStream = null;
      return;
    }
    chatVoice.micCtx = localCtx;
    chatVoice.micSource = chatVoice.micCtx.createMediaStreamSource(chatVoice.micStream);
    chatVoice.micNode = chatVoice.micCtx.createScriptProcessor(2048, 1, 1);
    chatVoice.pcm16kQueue = [];
    chatVoice.pcm16kLen = 0;
    chatVoice.vadMs = 0;
    chatVoice.micNode.onaudioprocess = (ev) => {
      if (gen !== chatVoice.voiceSessionGen || !chatVoice.active || !chatVoice.micCtx) return;
      const sr = chatVoice.micCtx.sampleRate || 48000;
      const ch = ev.inputBuffer.getChannelData(0);
      let s = 0;
      for (let i = 0; i < ch.length; i++) s += ch[i] * ch[i];
      const rms = Math.sqrt(s / Math.max(1, ch.length));
      const level = chatVoice.micMuted ? 0 : Math.min(1, rms * 13);
      chatVoice.lastEqLevel = level;
      updateEqBars(document.getElementById('cvEq'), level);
      updateEqBars(document.getElementById('ovEq'), level);
      if (chatVoice.screenActive) syncScreenOverlay(false);

      if (!chatVoice.micMuted && chatVoice.aiSpeaking) {
        const ms = (ch.length / sr) * 1000;
        if (rms > 0.042) {
          chatVoice.vadMs += ms;
          if (chatVoice.vadMs >= 150) {
            chatVoice.vadMs = 0;
            interruptChatVoice('vad');
          }
        } else {
          chatVoice.vadMs = Math.max(0, chatVoice.vadMs - ms * 0.5);
        }
      } else {
        chatVoice.vadMs = 0;
      }
      if (!chatVoice.micMuted && chatVoice.ready) {
        const r16 = cvResample16k(ch, sr);
        chatVoice.pcm16kQueue.push(r16);
        chatVoice.pcm16kLen += r16.length;
        // Cap buffered mic audio at 2.0s (32000 samples @ 16kHz) so slow turns never introduce permanent lag
        while (chatVoice.pcm16kLen > 32000 && chatVoice.pcm16kQueue.length > 1) {
          const dropped = chatVoice.pcm16kQueue.shift();
          chatVoice.pcm16kLen -= dropped.length;
        }
      }
    };
    const zero = chatVoice.micCtx.createGain();
    zero.gain.value = 0;
    chatVoice.micSource.connect(chatVoice.micNode);
    chatVoice.micNode.connect(zero);
    zero.connect(chatVoice.micCtx.destination);
    bindMicTrackEnded(localStream, gen);
  } catch (e) {
    if (gen !== chatVoice.voiceSessionGen) {
      if (localStream) try { localStream.getTracks().forEach(t => t.stop()); } catch (err) {}
      if ()FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW(localCtx && localCtx.state !== 'closed') try { localCtx.close(); } catch (err) {}
      return;
    }
    stopChatVoice('mic_err', true);
    showCvNotice('Mic error: ' + e.message);
    return;
  }

  let ws;
  try {
    ws = new WebSocket(wsUrl);
  } catch (e) {
    stopChatVoice('ws_err', true);
    showCvNotice('Invalid WS URL: ' + e.message);
    return;
  }
  chatVoice.ws = ws;
  ws.onopen = () => {
    if (gen !== chatVoice.voiceSessionGen || !chatVoice.active) {
      try { ws.close(); } catch (e) {}
      return;
    }
    const bridgeCfg = getCvBridgeCfg();
    const sysPrompts = {
      fr: 'Streaming Duplex Conversation! You are Felsic Live Assistant. Start in French (français), and switch immediately to whatever language the user speaks or asks for (English, French, Spanish, etc.). Stay silent when the user has not spoken or asked a question yet. When screen or camera frames are attached, describe and help with what is visible naturally and concisely.',
      es: 'Streaming Duplex Conversation! You are Felsic Live Assistant. Start in Spanish (español), and switch immediately to whatever language the user speaks or asks for (English, French, Spanish, etc.). Stay silent when the user has not spoken or asked a question yet. When screen or camera frames are attached, describe and help with what is visible naturally and concisely.',
      en: 'Streaming Duplex Conversation! You are Felsic Live Assistant. Start in English, and switch immediately to whatever language the user speaks or asks for (English, French, Spanish, etc.). Stay silent when the user has not spoken or asked a question yet. When screen or camera frames are attached, describe and help with what is visible naturally and concisely.'
    };
    ws.send(JSON.stringify({
      type: 'session.init',
      payload: {
        mode: 'full_duplex',
        fc_duplex: false,
        use_tts: true,
        generate_audio: true,
        max_slice_nums: 4,
        system_prompt: sysPrompts[bridgeCfg.language] || sysPrompts.en,
        felsic_bridge: bridgeCfg,
        config: { ls_decision_mode: 'binary', speak_threshold: 0.5, force_listen_count: 1 }
      }
    }));
  };
  ws.onmessage = (m) => {
    if (gen !== chatVoice.voiceSessionGen) return;
    let ev = null;
    try { ev = JSON.parse(m.data); } catch (e) { return; }
    const t = ev.type || '';
    if (t === 'session.created') {
      chatVoice.ready = true;
      chatVoice.modelFamily = ev.model_family || 'minicpm-o';
      chatVoice.pcm16kQueue = [];
      chatVoice.pcm16kLen = 0;
      syncLiveChrome();
      const stepMs = chatVoice.modelFamily === 'felsic-local-duplex' ? 500 : 1000;
      if (chatVoice.timer) clearInterval(chatVoice.timer);
      chatVoice.timer = setInterval(() => {
        if (!chatVoice.active || !chatVoice.ready || !chatVoice.ws || chatVoice.ws.readyState !== WebSocket.OPEN) return;
        if (chatVoice.inFlightCount > 0) {
          if (chatVoice.inFlightSince > 0 && (Date.now() - chatVoice.inFlightSince) > 7000) {
            chatVoice.inFlightCount = 0;
  chatVoice.lastAckedInputId = '';
            chatVoice.inFlightSince = 0;
          } else {
            return;
          }
        }
        const pcm = cvPop16k(chatVoice.modelFamily === 'felsic-local-duplex' ? 8000 : 16000);
        const inp = { input_id: 'cv_' + (++chatVoice.unitSeq), sample_rate: 16000, audio: cvFloat32ToB64(pcm) };
        if (chatVoice.pendingPhotoFrameB64) {
          inp.video_frames = [chatVoice.pendingPhotoFrameB64];
          inp.max_slice_nums = 4;
          chatVoice.pendingPhotoFrameB64 = '';
        } else if ((chatVoice.screenActive || chatVoice.camActive) && (Date.now() - chatVoice.lastFrameSentAt) >= 950) {
          const frameUrl = captureCompositeVisualFrameDataUrl(768, 432, 0.72);
          if (frameUrl) {
            inp.video_frames = [stripDataUrlBase64(frameUrl)];
            inp.max_slice_nums = chatVoice.screenActive ? 4 : 2;
            chatVoice.lastFrameSentAt = Date.now();
          }
        }
        if (chatVoice.pendingForceListen) {
          inp.force_listen = true;
          chatVoice.pendingForceListen = false;
        }
        chatVoice.inFlightCount++;
        chatVoice.inFlightSince = Date.now();
        chatVoice.ws.send(JSON.stringify({ type: 'input.append', input: inp }));
      }, stepMs);
    } else if (t === 'response.user.transcript' && ev.text) {
      clearBargeInSuppression();
      chatVoice.activeBotBubble = null;
      chatVoice.displayLocked = false;
      const attachedUrl = chatVoice.pendingPhotoForTranscript || '';
      chatVoice.pendingPhotoForTranscript = '';
      appendVoiceBubble('user', ev.text, attachedUrl);
      setOverlayCaption(ev.text);
    } else if (t === 'response.chat.display' && ev.text) {
      if (isBargeInSuppressed()) return;
      chatVoice.activeBotBubble = appendVoiceBubble('bot', ev.text);
      chatVoice.displayLocked = true;
      setOverlayCaption(ev.text);
    } else if (t === 'response.spoken.delta') {
      if (isBargeInSuppressed()) return;
      if (ev.audio) scheduleCvPcm(cvB64ToFloat32(ev.audio), ev.sample_rate || 24000);
      if (!chatVoice.displayLocked && Array.isArray(ev.steps)) {
        let chunk = '';
        for (const st of ev.steps) if (st.kind === 'text' && st.text) chunk += st.text;
        if (chunk) {
          if (!chatVoice.activeBotBubble) chatVoice.activeBotBubble = appendVoiceBubble('bot', chunk);
          else {
            chatVoice.activeBotBubble.textContent += chunk;
            if (chatVoice.activeTurnRecord) {
              chatVoice.activeTurnRecord.reply = chatVoice.activeBotBubble.textContent;
              saveSessions();
            }
            document.getElementById('stream').scrollTop = document.getElementById('stream').scrollHeight;
          }
          setOverlayCaption(chatVoice.activeBotBubble.textContent);
        }
      }
    } else if (t === 'response.output.delta') {
      if (ev.kind === 'listen') {
        if (!(typeof ev.input_id === 'string' && (ev.input_id.startsWith('cv_clear_') || ev.input_id.startsWith('cv_tx_')))) {
          if (!ev.input_id || ev.input_id !== chatVoice.lastAckedInputId) {
            if (ev.input_id) chatVoice.lastAckedInputId = ev.input_id;
            chatVoice.inFlightCount = Math.max(0, chatVoice.inFlightCount - 1);
            if (chatVoice.inFlightCount === 0) chatVoice.inFlightSince = 0;
          }
        }
        chatVoice.activeBotBubble = null;
        chatVoice.displayLocked = false;
        if (chatVoice.suppressActive && chatVoice.suppressPendingCommits <= 1) {
          clearBargeInSuppression();
        }
        return;
      }
      if (isBargeInSuppressed()) return;
      if (ev.kind === 'audio' && ev.audio) scheduleCvPcm(cvB64ToFloat32(ev.audio), 24000);
      else if (ev.kind === 'text' && ev.text && !chatVoice.displayLocked) {
        if (!chatVoice.activeBotBubble) chatVoice.activeBotBubble = appendVoiceBubble('bot', ev.text);
        else {
          chatVoice.activeBotBubble.textContent += ev.text;
          if (chatVoice.activeTurnRecord) {
            chatVoice.activeTurnRecord.reply = chatVoice.activeBotBubble.textContent;
            saveSessions();
          }
          document.getElementById('stream').scrollTop = document.getElementById('stream').scrollHeight;
        }
        setOverlayCaption(chatVoice.activeBotBubble.textContent);
      }
    } else if (t === 'response.spoken.end') {
      if (chatVoice.modelFamily === 'felsic-local-duplex') {
        clearBargeInSuppression();
        if (ev.reason === 'listen') flushCvAudio();
      }
      chatVoice.activeBotBubble = null;
      chatVoice.displayLocked = false;
    } else if (t === 'response.unit.committed' || t === 'response.done') {
      if (typeof ev.input_id === 'string' && (ev.input_id.startsWith('cv_clear_') || ev.input_id.startsWith('cv_tx_'))) return;
      if (!ev.input_id || ev.input_id !== chatVoice.lastAckedInputId) {
        if (ev.input_id) chatVoice.lastAckedInputId = ev.input_id;
        chatVoice.inFlightCount = Math.max(0, chatVoice.inFlightCount - 1);
        if (chatVoice.inFlightCount === 0) chatVoice.inFlightSince = 0;
      }
      if (chatVoice.suppressActive) {
        if (ev.input_id && chatVoice.suppressTargetInputId) {
          if (ev.input_id === chatVoice.suppressTargetInputId) {
            clearBargeInSuppression();
          } else {
            chatVoice.suppressPendingCommits = Math.max(1, chatVoice.suppressPendingCommits - 1);
          }
        } else if (chatVoice.suppressPendingCommits > 1) {
          chatVoice.suppressPendingCommits--;
        } else {
          clearBargeInSuppression();
        }
      }
    } else if (t === 'error' || t === 'response.error') {
      chatVoice.inFlightCount = Math.max(0, chatVoice.inFlightCount - 1);
      if (chatVoice.inFlightCount === 0) chatVoice.inFlightSince = 0;
      clearBargeInSuppression();
      const errTxt = (ev.error && (ev.error.message || ev.error)) || ev.message || 'Duplex error';
      showCvNotice(String(errTxt));
    } else if (t === 'session.closed') {
      stopChatVoice('closed', true);
    }
  };
  ws.onerror = () => {
    if (wsUrl === getMiniCpmWsUrl()) {
      miniCpmWsStatus = 'offline';
      updateModelChip();
    }
    if (gen === chatVoice.voiceSessionGen) {
      const expert = document.body.classList.contains('expert');
      showCvNotice(expert ? ('Voice WS unreachable: ' + rawWsUrl) : i18n('voice_not_ready'));
    }
  };
  ws.onclose = () => {
    if (gen === chatVoice.voiceSessionGen && chatVoice.active) stopChatVoice('closed', true);
  };
}

function stopChatVoice(reason = 'user', skipClose = false) {
  chatVoice.voiceSessionGen++;
  chatVoice.micSwapGen++;
  if (chatVoice.timer) { clearInterval(chatVoice.timer); chatVoice.timer = null; }
  if (chatVoice.interruptedTimer) { clearTimeout(chatVoice.interruptedTimer); chatVoice.interruptedTimer = null; }
  if (!skipClose && chatVoice.ws && chatVoice.ws.readyState === WebSocket.OPEN) {
    try { chatVoice.ws.send(JSON.stringify({ type: 'session.close' })); } catch (e) {}
  }
  if (chatVoice.ws) { try { chatVoice.ws.close(); } catch (e) {} chatVoice.ws = null; }
  chatVoice.active = false;
  chatVoice.ready = false;
  chatVoice.modelFamily = '';
  chatVoice.micMuted = false;
  chatVoice.micAutoSwapTimes = [];
  chatVoice.inFlightCount = 0;
  chatVoice.lastAckedInputId = '';
  chatVoice.inFlightSince = 0;
  chatVoice.pendingForceListen = false;
  chatVoice.interruptedUntil = 0;
  clearBargeInSuppression();
  chatVoice.displayLocked = false;
  chatVoice.pendingPhotoForTranscript = '';
  chatVoice.pendingPhotoFrameB64 = '';
  chatVoice.overlayCaption = '';
  chatVoice.overlayCaptionAt = 0;
  chatVoice.photoSeq++;
  setQuickPicker('');
  flushCvAudio();
  try {
    if (chatVoice.micNode) {
      chatVoice.micNode.onaudioprocess = null;
      chatVoice.micNode.disconnect();
    }
  } catch (e) {}
  try { if (chatVoice.micSource) chatVoice.micSource.disconnect(); } catch (e) {}
  try { if (chatVoice.micStream) chatVoice.micStream.getTracks().forEach(t => t.stop()); } catch (e) {}
  try { if (chatVoice.micCtx && chatVoice.micCtx.state !== 'closed') chatVoice.micCtx.close(); } catch (e) {}
  chatVoice.micNode = chatVoice.micSource = chatVoice.micStream = chatVoice.micCtx = null;
  if (chatVoice.camActive) stopWebcam(true);
  if (chatVoice.screenActive) stopScreenShare(true);
  else hideScreenOverlay();
  syncLiveChrome();
}

/* --- 3-Tier Floating Screen-Share Overlay Bar (Tauri v2 Window / Document PiP / Draggable Top Bar) --- */
function isTauriRuntime() {
  return !!(window.__TAURI__ && window.__TAURI__.core && typeof window.__TAURI__.core.invoke === 'function');
}

function isStandaloneOverlay() {
  try {
    return new URLSearchParams(window.location.search).get('overlay') === '1';
  } catch (e) {
    return false;
  }
}

function setOverlayCaption(rawText) {
  const clean = String(rawText || '').replace(/\s+/g, ' ').trim();
  if ()FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW(!clean) return;
  chatVoice.overlayCaption = clean.length > 140 ? ('\u2026' + clean.slice(-138)) : clean;
  chatVoice.overlayCaptionAt = Date.now();
  if (chatVoice.screenActive) syncScreenOverlay(false);
}

function getOverlayBarEl() {
  return document.getElementById('screenOverlayBar')
    || (chatVoice.pipWin && !chatVoice.pipWin.closed
      ? chatVoice.pipWin.document.getElementById('screenOverlayBar')
      : null);
}

function clampOverlayPosition() {
  const bar = document.getElementById('screenOverlayBar');
  if (!bar || bar.classList.contains('hidden') || !bar.classList.contains('dragged')) return;
  const vw = window.innerWidth || 1280;
  const vh = window.innerHeight || 820;
  const w = bar.offsetWidth || 420;
  const h = bar.offsetHeight || 44;
  const curL = parseInt(bar.style.left, 10);
  const curT = parseInt(bar.style.top, 10);
  const x = Math.max(8, Math.min(Math.max(8, vw - w - 8), Number.isFinite(curL) ? curL : 8));
  const y = Math.max(8, Math.min(Math.max(8, vh - h - 8), Number.isFinite(curT) ? curT : 12));
  bar.style.left = x + 'px';
  bar.style.top = y + 'px';
}

function buildOverlayStatePayload(forcePreview = false) {
  const now = Date.now();
  const capAge = chatVoice.overlayCaptionAt > 0 ? (now - chatVoice.overlayCaptionAt) : 0;
  const showCap = !!(chatVoice.overlayCaption && capAge < 12000);
  const st = {
    active: !!chatVoice.active,
    ready: !!chatVoice.ready,
    speaking: !!chatVoice.aiSpeaking,
    muted: !!chatVoice.micMuted,
    camActive: !!chatVoice.camActive,
    screenActive: !!chatVoice.screenActive,
    statusText: getLiveStatusText(),
    caption: showCap ? chatVoice.overlayCaption : '',
    captionFaded: showCap && capAge > 4500,
    collapsed: !!chatVoice.overlayCollapsed,
    previewOpen: !!chatVoice.overlayPreviewOpen,
    eqLevel: chatVoice.lastEqLevel || 0,
    lang: currentLang,
    canPopout: !isTauriRuntime() && !!(window.documentPictureInPicture && typeof window.documentPictureInPicture.requestWindow === 'function')
  };
  if (chatVoice.overlayPreviewOpen) {
    if (forcePreview || chatVoice.previewFrameSeq !== chatVoice.lastSentPreviewSeq) {
      st.previewUrl = chatVoice.lastPreviewDataUrl || '';
      chatVoice.lastSentPreviewSeq = chatVoice.previewFrameSeq;
    }
  } else {
    st.previewUrl = '';
  }
  return st;
}

function calcOverlayWindowSize(st) {
  if (st.collapsed) return { w: 280, h: 64 };
  if (st.previewOpen) return { w: 740, h: st.caption ? 308 : 258 };
  if (st.caption) return { w: 740, h: 112 };
  return { w: 740, h: 66 };
}

function renderOverlayDom(st, doc = document) {
  const bar = doc.getElementById('screenOverlayBar');
  if (!bar) return;
  bar.classList.toggle('speaking', !!st.speaking);
  bar.classList.toggle('muted', !!st.muted);
  bar.classList.toggle('collapsed', !!st.collapsed);
  bar.setAttribute('aria-label', i18n('voice_overlay_region'));

  const stLbl = doc.getElementById('ovStateLabel');
  if (stLbl) stLbl.textContent = st.statusText || i18n('voice_listening_screen');

  const muteBtn = doc.getElementById('ovMuteBtn');
  if (muteBtn) {
    muteBtn.classList.toggle('muted-on', !!st.muted);
    muteBtn.setAttribute('aria-pressed', st.muted ? 'true' : 'false');
    const lbl = i18n(st.muted ? 'voice_unmute' : 'voice_mute');
    muteBtn.title = lbl;
    muteBtn.setAttribute('aria-label', lbl);
    const icoOn = muteBtn.querySelector('.ico-mic');
    const icoOff = muteBtn.querySelector('.ico-mic-off');
    if (icoOn) icoOn.classList.toggle('hidden', !!st.muted);
    if (icoOff) icoOff.classList.toggle('hidden', !st.muted);
  }

  const camBtn = doc.getElementById('ovCamBtn');
  if (camBtn) {
    camBtn.classList.toggle('cam-on', !!st.camActive);
    camBtn.setAttribute('aria-pressed', st.camActive ? 'true' : 'false');
    const lbl = i18n(st.camActive ? 'voice_webcam_stop' : 'voice_webcam');
    camBtn.title = lbl;
    camBtn.setAttribute('aria-label', lbl);
    const icoOn = camBtn.querySelector('.ico-cam');
    const icoOff = camBtn.querySelector('.ico-cam-off');
    if (icoOn) icoOn.classList.toggle('hidden', !st.camActive);
    if (icoOff) icoOff.classList.toggle('hidden', !!st.camActive);
  }

  const intBtn = doc.getElementById('ovInterruptBtn');
  if (intBtn) {
    intBtn.classList.toggle('speaking', !!st.speaking);
    intBtn.classList.toggle('idle', !st.speaking);
    intBtn.title = i18n('voice_interrupt_title');
    intBtn.setAttribute('aria-label', i18n('voice_interrupt'));
  }

  const prevBtn = doc.getElementById('ovPreviewBtn');
  if (prevBtn) {
    prevBtn.classList.toggle('preview-on', !!st.previewOpen);
    prevBtn.setAttribute('aria-pressed', st.previewOpen ? 'true' : 'false');
    prevBtn.title = i18n('voice_overlay_show_preview');
    prevBtn.setAttribute('aria-label', i18n('voice_overlay_show_preview'));
  }

  const popBtn = doc.getElementById('ovPopoutBtn');
  if (popBtn) {
    popBtn.classList.toggle('hidden', !st.canPopout || isStandaloneOverlay() || doc !== document);
    popBtn.title = i18n('voice_overlay_popout');
    popBtn.setAttribute('aria-label', i18n('voice_overlay_popout'));
  }

  const colBtn = doc.getElementById('ovCollapseBtn');
  if (colBtn) {
    colBtn.setAttribute('aria-expanded', st.collapsed ? 'false' : 'true');
    const cLbl = i18n(st.collapsed ? 'voice_overlay_expand' : 'voice_overlay_collapse');
    colBtn.title = cLbl;
    colBtn.setAttribute('aria-label', cLbl);
  }

  const stopBtn = doc.getElementById('ovStopShareBtn');
  if (stopBtn) stopBtn.title = i18n('voice_screen_stop');
  const stopTxt = doc.getElementById('ovStopShareTxt');
  if (stopTxt) stopTxt.textContent = i18n('voice_screen_stop');
  const endBtn = doc.getElementById('ovEndBtn');
  if (endBtn) endBtn.title = i18n('voice_end_call');
  const endTxt = doc.getElementById('ovEndTxt');
  if (endTxt) endTxt.textContent = i18n('voice_stop');
  const prevTitle = doc.getElementById('ovPreviewTitle');
  if (prevTitle) prevTitle.textContent = i18n('voice_overlay_model_sees');
  const prevCloseBtn = doc.getElementById('ovPreviewCloseBtn');
  if (prevCloseBtn) {
    prevCloseBtn.title = i18n('voice_cam_hide');
    prevCloseBtn.setAttribute('aria-label', i18n('voice_cam_hide'));
  }
  const openBtn = doc.getElementById('ovOpenStudioBtn');
  if (openBtn) {
    const showOpenStudio = isStandaloneOverlay() || doc !== document;
    openBtn.classList.toggle('hidden', !showOpenStudio);
    openBtn.title = i18n('voice_overlay_open_studio');
    openBtn.setAttribute('aria-label', i18n('voice_overlay_open_studio'));
  }

  const capBox = doc.getElementById('ovCaption');
  const capTxt = doc.getElementById('ovCaptionTxt');
  if (capBox && capTxt) {
    const hasCap = !!st.caption && !st.collapsed;
    capBox.classList.toggle('hidden', !hasCap);
    capBox.classList.toggle('faded', !!st.captionFaded);
    if (hasCap) capTxt.textContent = st.caption;
  }

  const prevWrap = doc.getElementById('ovPreviewWrap');
  const prevImg = doc.getElementById('ovPreviewImg');
  if (prevWrap && prevImg) {
    const showPrev = !!st.previewOpen && !st.collapsed;
    prevWrap.classList.toggle('hidden', !showPrev);
    prevImg.alt = i18n('voice_overlay_preview_alt');
    if (showPrev && typeof st.previewUrl === 'string' && st.previewUrl.startsWith('data:image/') && prevImg.src !== st.previewUrl) {
      prevImg.src = st.previewUrl;
    }
  }

  updateEqBars(doc.getElementById('ovEq'), st.muted ? 0 : (st.eqLevel || 0));
  if (doc === document) clampOverlayPosition();
}

function captureOverlayPreviewThumb() {
  const thumb = captureCompositeVisualFrameDataUrl(384, 216, 0.65);
  if (thumb) {
    chatVoice.lastPreviewDataUrl = thumb;
    chatVoice.previewFrameSeq++;
  }
}

function startOverlayMaintenanceTimer() {
  if (chatVoice.overlayPreviewTimer) clearInterval(chatVoice.overlayPreviewTimer);
  chatVoice.overlayPreviewTimer = setInterval(() => {
    if (!chatVoice.screenActive) return;
    if (chatVoice.overlayPreviewOpen) captureOverlayPreviewThumb();
    syncScreenOverlay(true);
  }, 1100);
}

function showScreenOverlay() {
  chatVoice.overlayCollapsed = false;
  chatVoice.overlayPreviewOpen = false;
  chatVoice.lastPreviewDataUrl = '';
  chatVoice.previewFrameSeq = 0;
  chatVoice.lastSentPreviewSeq = -1;
  chatVoice.lastOverlaySizeKey = '';
  startOverlayMaintenanceTimer();

  const bar = getOverlayBarEl();
  if (bar && bar.ownerDocument === document) {
    bar.classList.remove('dragged');
    bar.style.left = '';
    bar.style.top = '';
  }

  const st = buildOverlayStatePayload(true);
  const sz = calcOverlayWindowSize(st);

  if (isTauriRuntime()) {
    chatVoice.tauriOverlayVisible = true;
    chatVoice.lastOverlaySizeKey = sz.w + 'x' + sz.h;
    window.__TAURI__.core.invoke('duplex_overlay_show', {
      stateJson: JSON.stringify(st),
      width: sz.w,
      height: sz.h
    }).catch(() => {
      chatVoice.tauriOverlayVisible = false;
      const b = getOverlayBarEl();
      if (b && chatVoice.screenActive) {
        b.classList.remove('hidden');
        renderOverlayDom(st, document);
      }
    });
    return;
  }

  if (bar) {
    bar.classList.remove('hidden');
    renderOverlayDom(st, bar.ownerDocument || document);
  }
}

function hideScreenOverlay() {
  if (chatVoice.overlayPreviewTimer) {
    clearInterval(chatVoice.overlayPreviewTimer);
    chatVoice.overlayPreviewTimer = null;
  }
  if (chatVoice.overlaySyncTimer) {
    clearTimeout(chatVoice.overlaySyncTimer);
    chatVoice.overlaySyncTimer = null;
  }
  chatVoice.overlayPreviewOpen = false;
  chatVoice.overlayCollapsed = false;
  chatVoice.lastPreviewDataUrl = '';
  chatVoice.lastSentPreviewSeq = -1;
  chatVoice.lastOverlaySizeKey = '';

  const bar = getOverlayBarEl();
  if (bar && bar.ownerDocument !== document) {
    try { document.body.appendChild(bar); } catch (e) {}
  }
  if (chatVoice.pipWin && !chatVoice.pipWin.closed) {
    try { chatVoice.pipWin.close(); } catch (e) {}
  }
  chatVoice.pipWin = null;
  if (bar) bar.classList.add('hidden');

  if (isTauriRuntime() && chatVoice.tauriOverlayVisible) {
    chatVoice.tauriOverlayVisible = false;
    window.__TAURI__.core.invoke('duplex_overlay_hide').catch(() => {});
  }
}

function syncScreenOverlay(force = false, forcePreview = false) {
  if (isStandaloneOverlay() || !chatVoice.screenActive) return;
  const now = Date.now();
  const elapsed = Math.max(0, now - chatVoice.overlaySyncAt);
  if (!force && elapsed < 160) {
    if (!chatVoice.overlaySyncTimer) {
      chatVoice.overlaySyncTimer = setTimeout(() => {
        chatVoice.overlaySyncTimer = null;
        syncScreenOverlay(true);
      }, 160 - elapsed);
    }
    return;
  }
  if (chatVoice.overlaySyncTimer) {
    clearTimeout(chatVoice.overlaySyncTimer);
    chatVoice.overlaySyncTimer = null;
  }
  chatVoice.overlaySyncAt = now;

  const st = buildOverlayStatePayload(forcePreview);
  const sz = calcOverlayWindowSize(st);
  if (isTauriRuntime() && chatVoice.tauriOverlayVisible) {
    const sizeKey = sz.w + 'x' + sz.h;
    const args = { stateJson: JSON.stringify(st) };
    if (sizeKey !== chatVoice.lastOverlaySizeKey) {
      chatVoice.lastOverlaySizeKey = sizeKey;
      args.width = sz.w;
      args.height = sz.h;
    }
    window.__TAURI__.core.invoke('duplex_overlay_sync', args).catch(() => {});
    return;
  }

  if (chatVoice.pipWin && !chatVoice.pipWin.closed) {
    const sizeKey = sz.w + 'x' + sz.h;
    if (sizeKey !== chatVoice.lastOverlaySizeKey) {
      chatVoice.lastOverlaySizeKey = sizeKey;
      try {
        if (typeof chatVoice.pipWin.resizeTo === 'function') {
          chatVoice.pipWin.resizeTo(sz.w, Math.max(108, sz.h + 24));
        }
      } catch (e) {}
    }
    renderOverlayDom(st, chatVoice.pipWin.document);
    return;
  }

  const bar = document.getElementById('screenOverlayBar');
  if (bar && !bar.classList.contains('hidden')) {
    renderOverlayDom(st, document);
  }
}

function toggleOverlayPreview() {
  chatVoice.overlayPreviewOpen = !chatVoice.overlayPreviewOpen;
  if (chatVoice.overlayPrev)FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW(iewOpen) captureOverlayPreviewThumb();
  syncScreenOverlay(true, true);
}

function toggleOverlayCollapse() {
  chatVoice.overlayCollapsed = !chatVoice.overlayCollapsed;
  syncScreenOverlay(true);
}

async function openOverlayPip() {
  if (!window.documentPictureInPicture || typeof window.documentPictureInPicture.requestWindow !== 'function') return;
  if (chatVoice.pipWin && !chatVoice.pipWin.closed) {
    try { chatVoice.pipWin.focus(); } catch (e) {}
    return;
  }
  const bar = getOverlayBarEl();
  if (!bar) return;
  try {
    const st = buildOverlayStatePayload(true);
    const sz = calcOverlayWindowSize(st);
    const pipWin = await window.documentPictureInPicture.requestWindow({
      width: sz.w,
      height: Math.max(108, sz.h + 24)
    });
    if (!chatVoice.screenActive) {
      try { pipWin.close(); } catch (e) {}
      return;
    }
    document.querySelectorAll('link[rel="stylesheet"], style').forEach(node => {
      pipWin.document.head.appendChild(node.cloneNode(true));
    });
    pipWin.document.body.classList.add('overlay-only');
    bar.classList.remove('dragged');
    bar.style.left = '';
    bar.style.top = '';
    pipWin.document.body.appendChild(bar);
    bar.classList.remove('hidden');
    chatVoice.pipWin = pipWin;
    chatVoice.lastOverlaySizeKey = sz.w + 'x' + sz.h;
    syncScreenOverlay(true, true);
    pipWin.addEventListener('pagehide', () => {
      chatVoice.pipWin = null;
      if (bar.ownerDocument !== document) {
        try { document.body.appendChild(bar); } catch (e) {}
      }
      if (chatVoice.screenActive) {
        bar.classList.remove('hidden');
        syncScreenOverlay(true, true);
      } else {
        bar.classList.add('hidden');
      }
    });
  } catch (e) {}
}

function makeOverlayDraggable() {
  if (chatVoice.overlayDragInit) return;
  const bar = document.getElementById('screenOverlayBar');
  const handle = document.getElementById('soDragHandle');
  if (!bar || !handle) return;
  chatVoice.overlayDragInit = true;

  let dragging = false;
  let offX = 0;
  let offY = 0;

  handle.addEventListener('pointerdown', (e) => {
    if (e.button !== 0 || isStandaloneOverlay() || (chatVoice.pipWin && !chatVoice.pipWin.closed)) return;
    const rect = bar.getBoundingClientRect();
    dragging = true;
    offX = e.clientX - rect.left;
    offY = e.clientY - rect.top;
    bar.classList.add('dragged');
    bar.style.left = Math.round(rect.left) + 'px';
    bar.style.top = Math.round(rect.top) + 'px';
    try { handle.setPointerCapture(e.pointerId); } catch (err) {}
  });

  handle.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    const vw = window.innerWidth || 1280;
    const vh = window.innerHeight || 820;
    const w = bar.offsetWidth || 420;
    const h = bar.offsetHeight || 44;
    const x = Math.max(8, Math.min(Math.max(8, vw - w - 8), Math.round(e.clientX - offX)));
    const y = Math.max(8, Math.min(Math.max(8, vh - h - 8), Math.round(e.clientY - offY)));
    bar.style.left = x + 'px';
    bar.style.top = y + 'px';
  });

  const endDrag = (e) => {
    if (!dragging) return;
    dragging = false;
    try { handle.releasePointerCapture(e.pointerId); } catch (err) {}
  };
  handle.addEventListener('pointerup', endDrag);
  handle.addEventListener('pointercancel', endDrag);
}

function dispatchOverlayAction(action) {
  if (isStandaloneOverlay()) {
    if (isTauriRuntime()) {
      window.__TAURI__.core.invoke('duplex_overlay_action', { action }).catch(() => {});
    }
    return;
  }
  switch (action) {
    case 'overlay_ready': syncScreenOverlay(true, true); break;
    case 'overlay_closed':
      chatVoice.tauriOverlayVisible = false;
      if (chatVoice.screenActive) {
        const bar = getOverlayBarEl();
        if (bar) {
          bar.classList.remove('hidden');
          syncScreenOverlay(true, true);
        }
      }
      break;
    case 'mute': toggleChatMute(); break;
    case 'cam': toggleWebcam(); break;
    case 'interrupt': interruptChatVoice('user'); break;
    case 'preview': toggleOverlayPreview(); break;
    case 'popout': openOverlayPip(); break;
    case 'stop_share': stopScreenShare(false); break;
    case 'focus_studio': window.focus(); break;
    case 'end': stopChatVoice('user'); break;
    case 'collapse': toggleOverlayCollapse(); break;
    default: break;
  }
}

function bindOverlayButtons() {
  const map = {
    ovMuteBtn: 'mute',
    ovCamBtn: 'cam',
    ovInterruptBtn: 'interrupt',
    ovPreviewBtn: 'preview',
    ovPreviewCloseBtn: 'preview',
    ovPopoutBtn: 'popout',
    ovStopShareBtn: 'stop_share',
    ovOpenStudioBtn: 'focus_studio',
    ovEndBtn: 'end',
    ovCollapseBtn: 'collapse'
  };
  Object.keys(map).forEach(id => {
    const el = document.getElementById(id);
    if (el) el.addEventListener('click', () => dispatchOverlayAction(map[id]));
  });
}

function initStandaloneOverlayMode() {
  document.body.classList.add('overlay-only');
  let initLang = 'en';
  try {
    const saved = localStorage.getItem(LANG_KEY);
    if (saved && I18N[saved]) initLang = saved;
    else {
      const nav = (navigator.language || 'en').slice(0, 2).toLowerCase();
      if (I18N[nav]) initLang = nav;
    }
  } catch (e) {}
  currentLang = initLang;
  const bar = document.getElementById('screenOverlayBar');
  if (bar) bar.classList.remove('hidden');
  bindOverlayButtons();
  renderOverlayDom({
    active: true,
    ready: true,
    speaking: false,
    muted: false,
    camActive: false,
    screenActive: true,
    statusText: i18n('voice_listening_screen'),
    caption: '',
    captionFaded: false,
    collapsed: false,
    previewOpen: false,
    previewUrl: '',
    eqLevel: 0,
    lang: currentLang,
    canPopout: false
  }, document);

  const handle = document.getElementById('soDragHandle');
  if (handle && isTauriRuntime() && window.__TAURI__.window && typeof window.__TAURI__.window.getCurrentWindow === 'function') {
    handle.addEventListener('mousedown', (e) => {
      if (e.button !== 0) return;
      Promise.resolve(window.__TAURI__.window.getCurrentWindow().startDragging()).catch(() => {});
    });
  }

  if (isTauriRuntime() && window.__TAURI__.event && typeof window.__TAURI__.event.listen === 'function') {
    window.__TAURI__.event.listen('duplex:state', (ev) => {
      let st = null;
      try { st = typeof ev.payload === 'string' ? JSON.parse(ev.payload) : ev.payload; } catch (e) {}
      if (!st) return;
      if (st.lang && I18N[st.lang]) currentLang = st.lang;
      renderOverlayDom(st, document);
    }).then(() => {
      window.__TAURI__.core.invoke('duplex_overlay_action', { action: 'overlay_ready' }).catch(() => {});
    }).catch(() => {});
  }
}

function syncCvEngineFromUrl() {
  const sel = document.getElementById('cvEngineSel');
  const wsIn = document.getElementById('cvWsUrl');
  const u = ((wsIn && wsIn.value) || '').trim();
  if (!sel) return;
  const miniUrl = getMiniCpmWsUrl();
  if (isDefaultLocalWsUrl(u)) sel.value = 'local';
  else if (!duplexEngineExplicitCustom && miniUrl && u === miniUrl) sel.value = 'minicpm';
  else sel.value = 'custom';
  updateModelSub();
}

async function loadStudioDuplexUrl() {
  try {
    const r = await fetch(API_BASE + '/v1/duplex/config');
    if (!r.ok) return;
    const d = await r.json();
    const rawU = (d && d.ws_url) ? d.ws_url.trim() : '';
    studioDuplexConfigured = !!rawU;
    const u = isDefaultLocalWsUrl(rawU) ? getDefaultProxyWsUrl() : rawU;
    studioDuplexWsUrl = u;
    const cvIn = document.getElementById('cvWsUrl');
    if (cvIn && (!cvIn.value || isDefaultLocalWsUrl(cvIn.value))) cvIn.value = u;
    syncCvEngineFromUrl();
    rebuildChatModelSelect();
    syncLiveChrome(false);
  } catch (e) {}
}

async function saveDuplexWsUrl(wsUrl) {
  if (!wsUrl) return;
  studioDuplexWsUrl = wsUrl;
  miniCpmWsStatus = 'unknown';
  try {
    await fetch(API_BASE + '/v1/duplex/config', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ws_url: wsUrl })
    });
  } catch (e) {}
  rebuildChatModelSelect();
}

async function onCvEngineChange() {
  const sel = document.getElementById('cvEngineSel');
  const wsIn = document.getElementById('cvWsUrl');
  if (!sel || !wsIn) return;
  const v = sel.value;
  if (v === 'local') {
    duplexEngineExplicitCustom = false;
    wsIn.value = getDefaultProxyWsUrl();
    // Persist canonical local bridge URL so switching origins (desktop <-> tunnel) never misclassifies it as remote.
    await saveDuplexWsUrl('ws://127.0.0.1:8080/backend');
  } else if (v === 'minicpm') {
    duplexEngineExplicitCustom = false;
    const savedMini = getMiniCpmWsUrl();
    if (savedMini) {
      wsIn.value = savedMini;
      await saveDuplexWsUrl(wsIn.value);
    } else {
      const det = document.getElementById('cvAdvDetails');
      if (det) det.open = true;
      wsIn.placeholder = 'ws://<workstation-ip>:8080/backend';
      wsIn.focus();
    }
  } else {
    duplexEngineExplicitCustom = true;
    const det = document.getElementById('cvAdvDetails');
    if (det) det.open = true;
    wsIn.focus();
    rebuildChatModelSelect();
  }
  updateModelSub();
}

async function connectMiniCpmO55() {
  const input = document.getElementById('minicpmUrlInput');
  const msg = document.getElementById('minicpmActionMsg');
  const raw = ((input && input.value) || '').trim();
  if (!raw) {
    if (msg) { msg.textContent = i18n('minicpm_url_ph'); msg.style.color = 'var(--amber)'; }
    return;
  }
  if (raw.startsWith('ws://') || raw.startsWith('wss://')) {
    duplexEngineExplicitCustom = false;
    try { localStorage.setItem(MINICPM_WS_KEY, raw); } catch (e) {}
    const wsIn = document.getElementById('cvWsUrl');
    if (wsIn) wsIn.value = raw;
    await saveDuplexWsUrl(raw);
    syncCvEngineFromUrl();
    await refreshModels();
    const afterMsg = document.getElementById('minicpmActionMsg');
    if (afterMsg) { afterMsg.textContent = 'MiniCPM-o 5.5 WS saved: ' + raw; afterMsg.style.color = 'var(--green)'; }
    return;
  }
  if (raw.startsWith('http://')) {
    if (msg) { msg.textContent = 'Connecting MiniCPM-o 5.5...'; msg.style.color = 'var(--muted)'; }
    try {
      const r = await fetch(API_BASE + '/v1/endpoints', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          id: 'minicpm-o-5.5',
          name: 'MiniCPM-o 5.5',
          url: raw,
          role: 'primary',
          supports_vision: true,
          probe: true
        })
      });
      const d = await r.json();
      if (!r.ok) {
        if (msg) { msg.textContent = d.error || 'Failed to register MiniCPM-o 5.5'; msg.style.color = 'var(--red)'; }
        return;
      }
      const statusText = d.online ? ('MiniCPM-o 5.5 online (' + (d.last_latency_ms || 0) + 'ms)') : 'Saved (server offline)';
      const statusColor = d.online ? 'var(--green)' : 'var(--amber)';
      await refreshEndpoints();
      await refreshModels();
      const afterMsg = document.getElementById('minicpmActionMsg');
      if (afterMsg) { afterMsg.textContent = statusText; afterMsg.style.color = statusColor; }
    } catch (e) {
      if (msg) { msg.textContent = 'Daemon unreachable'; msg.style.color = 'var(--red)'; }
    }
    return;
  }
  if (msg) { msg.textContent = 'Use ws://... (Full-Duplex) or http://... (OpenAI / llama-omni-server)'; msg.style.color = 'var(--red)'; }
}

function useMiniCpmO55InChat() {
  showView('home');
  const epSel = document.getElementById('chatEndpointSelect');
  if (epSel && endpointsCache.some(e => e.id === 'minicpm-o-5.5')) {
    epSel.value = 'minicpm-o-5.5';
    selectedChatModel = '';
    savedChatModelPref = '';
    try { localStorage.removeItem(CHAT_MODEL_KEY); } catch (e) {}
    syncEndpointSelectors();
    setTaskMode('chat');
    return;
  }
  const activeWs = getMiniCpmWsUrl();
  if (activeWs) {
    duplexEngineExplicitCustom = false;
    selectedChatModel = MINICPM_CHAT_MODEL_ID;
    savedChatModelPref )FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW(= MINICPM_CHAT_MODEL_ID;
    try { localStorage.setItem(CHAT_MODEL_KEY, selectedChatModel); } catch (e) {}
    if (!chatVoice.active) {
      const wsIn = document.getElementById('cvWsUrl');
      if (wsIn) wsIn.value = activeWs;
      syncCvEngineFromUrl();
    }
    setTaskMode('chat');
    rebuildChatModelSelect();
    const inp = document.getElementById('promptInput');
    if (inp) inp.focus();
  } else {
    setTaskMode('chat');
    setCvPopoverOpen(true);
  }
}

/* --- Network Endpoints Management (Workstation / LAN) --- */
function syncEndpointSelectors() {
  const chatSel = document.getElementById('chatEndpointSelect');
  const cvHeavy = document.getElementById('cvHeavySel');
  const prevChat = chatSel ? chatSel.value : '';
  const prevHeavy = cvHeavy ? cvHeavy.value : '';

  if (chatSel) {
    chatSel.innerHTML = '';
    endpointsCache.forEach(e => {
      const opt = document.createElement('option');
      opt.value = e.id;
      opt.textContent = `${e.name || e.id}${e.online ? ' (online)' : ''}`;
      chatSel.appendChild(opt);
    });
    if (prevChat && endpointsCache.some(e => e.id === prevChat)) {
      chatSel.value = prevChat;
    } else {
      const pri = endpointsCache.find(e => e.role === 'primary');
      if (pri) chatSel.value = pri.id;
    }
    chatSel.classList.toggle('hidden', taskMode !== 'chat' || endpointsCache.length <= 1);
  }
  if (cvHeavy) {
    cvHeavy.innerHTML = '';
    const noneOpt = document.createElement('option');
    noneOpt.value = '';
    noneOpt.textContent = i18n('voice_heavy_none');
    cvHeavy.appendChild(noneOpt);
    endpointsCache.forEach(e => {
      const opt = document.createElement('option');
      opt.value = e.id;
      opt.textContent = `${e.name || e.id}${e.online ? ' (online)' : ''}`;
      cvHeavy.appendChild(opt);
    });
    if (prevHeavy && endpointsCache.some(e => e.id === prevHeavy)) {
      cvHeavy.value = prevHeavy;
    } else {
      const escDef = endpointsCache.find(e => e.role === 'escalate');
      if (escDef) cvHeavy.value = escDef.id;
    }
  }
  rebuildChatModelSelect();
}

async function refreshEndpoints() {
  try {
    const r = await fetch(API_BASE + '/v1/endpoints');
    if (!r.ok) return;
    const data = await r.json();
    endpointsCache = Array.isArray(data.endpoints) ? data.endpoints : [];
    syncEndpointSelectors();

    const grid = document.getElementById('endpointsGrid');
    if (!grid) return;
    if (!endpointsCache.length) {
      grid.innerHTML = `<div class="card" style="grid-column:1/-1;color:var(--muted);font-size:13px">${escapeHtml(i18n('lan_empty'))}</div>`;
      return;
    }
    grid.innerHTML = endpointsCache.map(ep => {
      const modelsStr = (Array.isArray(ep.discovered_models) && ep.discovered_models.length)
        ? ep.discovered_models.slice(0, 4).join(', ')
        : (ep.default_model || 'auto');
      return `<div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px">
          <h3>${escapeHtml(ep.name || ep.id)}</h3>
          <div style="display:flex;gap:6px">
            <span class="badge">${escapeHtml(ep.role || 'chat')}</span>
            <span class="badge ${ep.online ? 'completed' : 'failed'}">${ep.online ? ('online ' + (ep.last_latency_ms || 0) + 'ms') : 'offline'}</span>
          </div>
        </div>
        <div style="font-size:12px;color:var(--cyan);margin-top:6px;word-break:break-all">${escapeHtml(ep.url || '')}</div>
        <div style="font-size:11px;color:var(--muted);margin-top:4px">ID: <code>${escapeHtml(ep.id)}</code> &middot; Models: ${escapeHtml(modelsStr)} &middot; Vision: ${ep.supports_vision ? 'yes' : 'no'}</div>
        ${ep.last_error ? `<div style="font-size:11px;color:var(--red);margin-top:4px">${escapeHtml(ep.last_error)}</div>` : ''}
        <div class="ep-actions">
          <button type="button" class="pill-btn" data-ep-action="probe" data-ep-id="${escapeHtml(ep.id)}">${escapeHtml(i18n('lan_probe'))}</button>
          ${ep.role !== 'primary' ? `<button type="button" class="pill-btn active" data-ep-action="primary" data-ep-id="${escapeHtml(ep.id)}">${escapeHtml(i18n('lan_set_primary'))}</button>` : ''}
          <button type="button" class="pill-btn danger" data-ep-action="delete" data-ep-id="${escapeHtml(ep.id)}">${escapeHtml(i18n('lan_delete'))}</button>
        </div>
      </div>`;
    }).join('');
  } catch (e) {}
}

async function addEndpoint() {
  const msg = document.getElementById('epFormMsg');
  const payload = {
    id: (document.getElementById('epId').value || '').trim(),
    name: (document.getElementById('epName').value || '').trim(),
    url: (document.getElementById('epUrl').value || '').trim(),
    default_model: (document.getElementById('epModel').value || '').trim(),
    role: document.getElementById('epRole').value || 'chat',
    api_key: (document.getElementById('epKey').value || '').trim(),
    supports_vision: !!document.getElementById('epVision').checked,
    probe: true
  };
  if (!payload.id || !payload.url) {
    if (msg) { msg.textContent = 'ID and URL are required.'; msg.style.color = 'var(--red)'; }
    return;
  }
  if (msg) { msg.textContent = 'Adding & probing...'; msg.style.color = 'var(--muted)'; }
  try {
    const r = await fetch(API_BASE + '/v1/endpoints', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload)
    });
    const d = await r.json();
    if (!r.ok) {
      if (msg) { msg.textContent = d.error || 'Failed to add endpoint'; msg.style.color = 'var(--red)'; }
      return;
    }
    if (msg) {
      msg.textContent = d.online ? ('Added & online (' + (d.last_latency_ms || 0) + 'ms)') : 'Saved (currently offline)';
      msg.style.color = d.online ? 'var(--green)' : 'var(--amber)';
    }
    document.getElementById('epId').value = '';
    document.getElementById('epName').value = '';
    document.getElementById('epUrl').value = '';
    document.getElementById('epModel').value = '';
    document.getElementById('epKey').value = '';
    await refreshEndpoints();
    await refreshModels();
  } catch (e) {
    if (msg) { msg.textContent = 'Daemon unreachable'; msg.style.color = 'var(--red)'; }
  }
}

async function handleEndpointAction(action, id) {
  if (!id) return;
  if (action === 'probe') {
    await fetch(API_BASE + '/v1/endpoints/probe', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ id })
    });
  } else if (action === 'primary') {
    await fetch(API_BASE + '/v1/endpoints/primary', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ id })
    });
  } else if (action === 'delete') {
    await fetch(API_BASE + '/v1/endpoints/' + encodeURIComponent(id), { method: 'DELETE' });
  }
  await refreshEndpoints();
  await refreshModels();
}

function bindEvents() {
  const on = (id, ev, fn) => {
    const el = document.getElementById(id);
    if (el) el.addEventListener(ev, fn);
    else console.warn('[Felsic] bindEvents: missing element #' + id);
  };
  on('brandHome', 'click', e => { e.preventDefault(); showView('home'); });
  on('closeSbBtn', 'click', toggleSidebar);
  on('openSbBtn', 'click', toggleSidebar);
  on('newSessionBtn', 'click', newSession);
  on('sbGpuCard', 'click', () => showView('monitor'));
  on('expertSwitch', 'click', toggleExpertMode);
  on('gpuModePill', 'click', toggleGpuMode);
  on('monitorModeBtn', 'click', toggleGpuMode);
  on('advBtn', 'click', toggleAdv);
  on('setupCalloutBtn', 'click', () => { showView('models'); setModelsTab('discover'); });
  on('modelStatus', 'click', () => {
    const chip = document.getElementById('modelStatus');
    if (chip && chip.classList.contains('clickable')) { showView('models'); setModelsTab('discover'); }
  });
  document.querySelectorAll('#modelsTabs .models-tab').forEach(btn => {
    btn.addEventListener('click', () => setModelsTab(btn.dataset.mtab));
  });
  const catSearchInput = document.getElementById('catalogSearch');
  if (catSearchInput) {
    catSearchInput.addEventListener('input', e => {
      catalogQuery = e.target.value || '';
      renderCatalogFromCache();
    });
  }
  document.querySelectorAll('#catalogFilters .chip[data-cflt]').forEach(btn => {
    btn.addEventListener('click', () => {
      catalogFilter = btn.dataset.cflt || 'all';
      document.querySelectorAll('#catalogFilters .chip[data-cflt]').forEach(b => {
        b.classList.toggle('active', b === btn);
      });
      renderCatalogFromCache();
    });
  });
  on('promptInput', 'keydown', onComposerKey);
  on('pillImage', 'click', () => setTaskMode('image'));
  on('pillVideo', 'click', () => setTaskMode('video'));
  on('pillChat', 'click', () => setTaskMode('chat'));
  on('liveLaunchBtn', 'click', launchLiveOneClick);
  on('liveCfgBtn', 'click', toggleChatVoiceCfg);
  on('cvPopCloseBtn', 'click', () => setCvPopoverOpen(false, true));
  on('cvNoticeCloseBtn', 'click', clearCvNotice);
  on('cvCamPreviewBtn', 'click', toggleWebcamPreviewFromPopover);
  on('cvStartBtn', 'click', toggleChatVoice);
  on('cvMuteBtn', 'click', toggleChatMute);
  on('cvMicMenuBtn', 'click', () => toggleQuickPicker('audio'));
  on('cvInterruptBtn', 'click', () => interruptChatVoice('user'));
  on('cvCamBtn', 'click', toggleWebcam);
  on('cvCamMenuBtn', 'click', () => toggleQuickPicker('cam'));
  on('cvScreenBtn', 'click', toggleScreenShare);
  on('cvQuickCloseBtn', 'click', () => setQuickPicker('', true));
  on('cvSnapBtn', 'click', snapWebcamPhoto);
  on('cvStopCamBtn', 'click', stopAllActiveVideoSources);
  on('cvCfgBtn', 'click', toggleChatVoiceCfg);
  on('cvAdvDetails', 'toggle', () => { if (cvPopoverOpen) positionCvPopover(); });
  let lastCompactVp = window.innerWidth <= 900;
  window.addEventListener('resize', () => {
    const isCompact = window.innerWidth <= 900;
    if (isCompact !== lastCompactVp) {
      lastCompactVp = isCompact;
      const sb = document.getElementById('sidebar');
      const ob = document.getElementById('openSbBtn');
      if (sb) {
        sb.classList.toggle('collapsed', isCompact);
        if (ob) ob.style.display = isCompact ? 'inline-flex' : 'none';
      }
    }
    if (cvPopoverOpen) positionCvPopover();
    if (cvQuickMode) positionQuickPicker();
    clampOverlayPosition();
  });
  window.addEventListener('keydown', e => {
    if (e.key === 'Escape') {
      const authOv = document.getElementById('authOverlay');
      if (authOv && !authOv.classList.contains('hidden')) return;
      if (cvQuickMode) {
        e.preventDefault();
        setQuickPicker('', true);
      } else if (cvPopoverOpen) {
        e.preventDefault();
        setCvPopoverOpen(false, true);
      }
    }
  }, true);
  document.addEventListener('click', e => {
    const t = e.target;
    const path = typeof e.composedPath === 'function' ? e.composedPath() : [];
    if (cvQuickMode) {
      const pop = document.getElementById('cvQuickPop');
      const micMenu = document.getElementById('cvMicMenuBtn');
      const camMenu = document.getElementById('cvCamMenuBtn');
      const inPop = pop && (pop.contains(t) || path.includes(pop));
      const inMic = micMenu && (micMenu.contains(t) || path.includes(micMenu));
      const inCam = camMenu && (camMenu.contains(t) || path.includes(camMenu));
      if (!inPop && !inMic && !inCam) setQuickPicker('');
    }
    if (!cvPopoverOpen) return;
    const drawer = document.getElementById('cvDrawer');
    const cfgBtn = document.getElementById('cvCfgBtn');
    const liveCfgBtn = document.getElementById('liveCfgBtn');
    if (drawer && (drawer.contains(t) || path.includes(drawer))) return;
    if (cfgBtn && (cfgBtn.contains(t) || path.includes(cfgBtn))) return;
    if (liveCfgBtn && (liveCfgBtn.contains(t) || path.includes(liveCfgBtn))) return;
    setCvPopoverOpen(false);
  });
  on('cvMicSel', 'change', () => {
    saveCvPrefs();
    if (chatVoice.active) hotSwapMicStream();
  });
  on('cvSpkSel', 'change', onCvSpkChange);
  on('cvCamSel')FELSIC_UI_RAW")
  + std::string(R"FELSIC_UI_RAW(, 'change', () => {
    const camSel = document.getElementById('cvCamSel');
    chatVoice.camExplicitDefault = !!(camSel && camSel.value === '');
    saveCvPrefs();
    if (chatVoice.camActive) startWebcam();
  });
  bindOverlayButtons();
  makeOverlayDraggable();
  if (navigator.mediaDevices && typeof navigator.mediaDevices.addEventListener === 'function') {
    navigator.mediaDevices.addEventListener('devicechange', () => refreshCvMediaDevices());
  }
  if (isTauriRuntime() && window.__TAURI__.event && typeof window.__TAURI__.event.listen === 'function') {
    window.__TAURI__.event.listen('duplex:action', (ev) => {
      if (typeof ev.payload === 'string') dispatchOverlayAction(ev.payload);
    }).catch(() => {});
  }
  on('cvTestSpkBtn', 'click', testCvHeadset);
  on('cvEngineSel', 'change', onCvEngineChange);
  on('cvWsUrl', 'change', async () => {
    const wsIn = document.getElementById('cvWsUrl');
    const engSel = document.getElementById('cvEngineSel');
    const val = (wsIn && wsIn.value) ? wsIn.value.trim() : '';
    if (engSel && engSel.value === 'custom') {
      duplexEngineExplicitCustom = true;
    } else if (engSel && engSel.value === 'minicpm' && isNonLoopbackWsUrl(val)) {
      duplexEngineExplicitCustom = false;
      try { localStorage.setItem(MINICPM_WS_KEY, val); } catch (e) {}
    }
    if (val) await saveDuplexWsUrl(val);
    syncCvEngineFromUrl();
  });
  on('cvHeavySel', 'change', pushCvConfig);
  on('cvLangSel', 'change', pushCvConfig);
  document.querySelectorAll('#imageModelSwitch .seg-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const next = btn.dataset.imgModel;
      if (next !== 'klein-9b' && next !== 'h3-image') return;
      selectedImageModel = next;
      try { localStorage.setItem(IMG_MODEL_KEY, selectedImageModel); } catch (e) {}
      applyImageModelDefaults();
      document.querySelectorAll('#imageModelSwitch .seg-btn').forEach(b => {
        const act = b.dataset.imgModel === selectedImageModel;
        b.classList.toggle('active', act);
        b.setAttribute('aria-pressed', act ? 'true' : 'false');
      });
      if (taskMode === 'image') {
        document.getElementById('modelTitle').textContent = selectedImageModel === 'h3-image' ? 'H3 Image' : 'Klein 9B';
        updateModelSub();
        updateModelChip();
      }
    });
  });
  on('attachImgBtn', 'click', () => {
    const input = document.getElementById('imgFileInput');
    if (input) input.click();
  });
  on('imgFileInput', 'change', e => {
    const f = e.target && e.target.files ? e.target.files[0] : null;
    handleAttachFile(f);
  });
  on('presetSelect', 'change', applyPreset);
  on('chatEndpointSelect', 'change', () => {
    const ep = selectedChatEndpoint();
    if (ep && ep.id !== 'strata-local' && selectedChatModel === MINICPM_CHAT_MODEL_ID) {
      selectedChatModel = '';
      savedChatModelPref = '';
      try { localStorage.removeItem(CHAT_MODEL_KEY); } catch (e) {}
    }
    syncEndpointSelectors();
    if (taskMode === 'chat') setTaskMode('chat');
    pushCvConfig();
  });
  on('chatModelSelect', 'change', () => {
    const cmSel = document.getElementById('chatModelSelect');
    if (!cmSel) return;
    selectedChatModel = cmSel.value;
    savedChatModelPref = selectedChatModel;
    try {
      if (selectedChatModel) localStorage.setItem(CHAT_MODEL_KEY, selectedChatModel);
      else localStorage.removeItem(CHAT_MODEL_KEY);
    } catch (e) {}
    if (isMiniCpmSelected() && !chatVoice.active) {
      const wsIn = document.getElementById('cvWsUrl');
      const miniUrl = getMiniCpmWsUrl();
      if (wsIn && miniUrl) wsIn.value = miniUrl;
      syncCvEngineFromUrl();
    }
    if (taskMode === 'chat') {
      const ep = selectedChatEndpoint();
      const localMdl = localSelectedChatModel();
      document.getElementById('modelTitle').textContent = isMiniCpmSelected()
        ? 'MiniCPM-o 5.5'
        : ((ep && ep.id !== 'strata-local')
          ? (ep.name || ep.id)
          : (shortModelName(localMdl) || (ep ? (ep.name || ep.id) : i18n('chat_chip'))));
      updateModelSub();
      updateModelChip();
    }
    pushCvConfig();
  });
  on('addEpBtn', 'click', addEndpoint);
  on('probeAllEpBtn', 'click', async () => {
    await fetch(API_BASE + '/v1/endpoints/probe', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}'
    });
    await refreshEndpoints();
  });
  const epGrid = document.getElementById('endpointsGrid');
  if (epGrid) {
    epGrid.addEventListener('click', e => {
      const btn = e.target.closest('button[data-ep-action]');
      if (!btn) return;
      handleEndpointAction(btn.dataset.epAction, btn.dataset.epId);
    });
  }
  on('sendBtn', 'click', submitPrompt);
  on('langSelect', 'change', e => applyLanguage(e.target.value));
  document.querySelectorAll('#langSeg .lang-seg-btn').forEach(btn => {
    btn.addEventListener('click', () => applyLanguage(btn.dataset.lang));
  });
  document.querySelectorAll('.nav-item[data-view]').forEach(btn => {
    btn.addEventListener('click', () => showView(btn.dataset.view));
  });
  document.querySelectorAll('img[data-logo]').forEach(img => {
    img.addEventListener('error', () => { img.style.display = 'none'; });
    if (img.complete && img.naturalWidth === 0) img.style.display = 'none';
  });
  const submitAuth = async () => {
    const inp = document.getElementById('authTokenInput');
    const tok = inp ? inp.value.trim() : '';
    if (!tok) { showAuthOverlay(i18n('auth_invalid')); return; }
    apiToken = tok;
    try {
      const r = await fetch(API_BASE + '/v1/models');
      if (r.ok) {
        try { localStorage.setItem(TOKEN_KEY, tok); } catch (e) {}
        const ov = document.getElementById('authOverlay');
        if (ov) ov.classList.add('hidden');
        refreshGpus();
        refreshModels();
        refreshEndpoints();
        loadStudioDuplexUrl();
      } else {
        apiToken = '';
        showAuthOverlay(i18n('auth_invalid'));
      }
    } catch (e) {
      apiToken = '';
      showAuthOverlay(i18n('auth_invalid'));
    }
  };
  on('authSubmitBtn', 'click', submitAuth);
  on('authTokenInput', 'keydown', e => { if (e.key === 'Enter') submitAuth(); });
  on('stream', 'click', e => {
    const btn = e.target && e.target.closest ? e.target.closest('.code-copy') : null;
    if (!btn) return;
    const card = btn.closest('.code-card');
    const codeEl = card ? card.querySelector('pre code') : null;
    const rawCode = codeEl ? codeEl.textContent : '';
    const markCopied = () => {
      btn.classList.add('copied');
      btn.textContent = i18n('code_copied');
      if (btn._copyTimer) clearTimeout(btn._copyTimer);
      btn._copyTimer = setTimeout(() => {
        btn.classList.remove('copied');
        btn.textContent = i18n('code_copy');
      }, 1800);
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(rawCode).then(markCopied).catch(() => {
        if (copyTextFallback(rawCode)) markCopied();
      });
    } else if (copyTextFallback(rawCode)) {
      markCopied();
    }
  });
  if (window.innerWidth <= 900) {
    const sb = document.getElementById('sidebar');
    const ob = document.getElementById('openSbBtn');
    if (sb && !sb.classList.contains('collapsed')) {
      sb.classList.add('collapsed');
      if (ob) ob.style.display = 'inline-flex';
    }
  }
  document.addEventListener('click', (e) => {
    if (window.innerWidth > 900) return;
    const sb = document.getElementById('sidebar');
    if (!sb || sb.classList.contains('collapsed')) return;
    const ob = document.getElementById('openSbBtn');
    if (sb.contains(e.target) || (ob && ob.contains(e.target))) return;
    toggleSidebar();
  });
}

if (isStandaloneOverlay()) {
  initStandaloneOverlayMode();
} else {
  bindEvents();
  loadState();
  let initLang = 'en';
  try {
    const saved = localStorage.getItem(LANG_KEY);
    if (saved && I18N[saved]) initLang = saved;
    else {
      const nav = (navigator.language || 'en').slice(0, 2).toLowerCase();
      if (I18N[nav]) initLang = nav;
    }
  } catch (e) {}
  applyLanguage(initLang);
  refreshGpus();
  refreshModels();
  refreshEndpoints();
  loadStudioDuplexUrl();
  refreshCvMediaDevices();
  setInterval(refreshGpus, 3000);
}
</script>
</body>
</html>
)FELSIC_UI_RAW");
} // namespace felsic::ui
