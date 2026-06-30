#!/usr/bin/env node

import { existsSync } from 'node:fs';
import { appendFile, stat } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const ASSIGN_ID = '2172';
const PROBLEM_ID = '29118';
const PROGRAM_LANGUAGE = 'c';
const JUDGE_URL = `https://judge.buaa.edu.cn/assignment/programList.jsp?proNum=2&assignID=${ASSIGN_ID}`;
const CDP_URL = process.env.JUDGE_CDP_URL || `http://127.0.0.1:${process.env.JUDGE_CDP_PORT || 9222}`;
const MAX_SOURCE_BYTES = 8 * 1024 * 1024;
const DEFAULT_TIMEOUT_MS = Number(process.env.JUDGE_TIMEOUT_MS || 180000);

const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const projectRoot = path.resolve(scriptDir, '..');
const resultLogPath = path.join(projectRoot, 'submit-results.jsonl');

function usage() {
    return [
        'Usage:',
        '  node tools/judge-submit.mjs <source.c>',
        '  node tools/judge-submit.mjs --parse-current',
        '',
        'Before submitting, start a controllable Chrome window:',
        '  powershell -ExecutionPolicy Bypass -File tools/open-debug-chrome.ps1',
        '',
        `Target: assignID=${ASSIGN_ID}, problemID=${PROBLEM_ID}, language=${PROGRAM_LANGUAGE}`,
        `CDP endpoint: ${CDP_URL}`,
    ].join('\n');
}

function parseArgs(argv) {
    const args = [...argv];
    const opts = {
        help: false,
        parseCurrent: false,
        source: null,
    };

    for (let i = 0; i < args.length; i++) {
        const arg = args[i];
        if (arg === '-h' || arg === '--help') {
            opts.help = true;
        } else if (arg === '--parse-current') {
            opts.parseCurrent = true;
        } else if (!opts.source) {
            opts.source = arg;
        } else {
            throw new Error(`Unexpected argument: ${arg}`);
        }
    }

    if (!opts.help && !opts.parseCurrent && !opts.source) {
        throw new Error('Missing source file.');
    }
    if (opts.parseCurrent && opts.source) {
        throw new Error('--parse-current does not accept a source file.');
    }

    return opts;
}

function applyLocalNoProxy() {
    const required = ['127.0.0.1', 'localhost', '::1'];
    const current = process.env.NO_PROXY || process.env.no_proxy || '';
    const values = new Set(current.split(',').map((item) => item.trim()).filter(Boolean));
    for (const item of required) {
        values.add(item);
    }
    const merged = [...values].join(',');
    process.env.NO_PROXY = merged;
    process.env.no_proxy = merged;
}

async function resolveCdpEndpoint(endpointUrl) {
    if (endpointUrl.startsWith('ws://') || endpointUrl.startsWith('wss://')) {
        return endpointUrl;
    }

    const versionUrl = new URL('/json/version', endpointUrl);
    const response = await fetch(versionUrl, { signal: AbortSignal.timeout(3000) });
    if (!response.ok) {
        throw new Error(`GET ${versionUrl.toString()} returned HTTP ${response.status}`);
    }

    const version = await response.json();
    if (!version.webSocketDebuggerUrl) {
        throw new Error(`GET ${versionUrl.toString()} did not return webSocketDebuggerUrl.`);
    }

    return version.webSocketDebuggerUrl;
}

async function validateSource(sourceArg) {
    const sourcePath = path.resolve(process.cwd(), sourceArg);

    if (!existsSync(sourcePath)) {
        throw new Error(`Source file does not exist: ${sourcePath}`);
    }

    const info = await stat(sourcePath);
    if (!info.isFile()) {
        throw new Error(`Source path is not a file: ${sourcePath}`);
    }

    if (path.extname(sourcePath).toLowerCase() !== '.c') {
        throw new Error('Only .c source files are accepted for this judge problem.');
    }

    if (info.size > MAX_SOURCE_BYTES) {
        throw new Error(`Source file is too large: ${info.size} bytes, max ${MAX_SOURCE_BYTES} bytes.`);
    }

    return { path: sourcePath, size: info.size };
}

async function connectChrome() {
    try {
        applyLocalNoProxy();
        const endpoint = await resolveCdpEndpoint(CDP_URL);
        return await chromium.connectOverCDP(endpoint);
    } catch (error) {
        const cleanMessage = String(error.message || error).replace(/\x1b\[[0-9;]*m/g, '');
        throw new Error(
            [
                `Could not connect to Chrome at ${CDP_URL}.`,
                'Start Chrome first with:',
                '  powershell -ExecutionPolicy Bypass -File tools/open-debug-chrome.ps1',
                'If port 9222 is occupied, use:',
                '  powershell -ExecutionPolicy Bypass -File tools/open-debug-chrome.ps1 -Port 9223',
                '  $env:JUDGE_CDP_PORT=9223',
                'Then log in to BUAA Judge in that Chrome window.',
                `Original error: ${cleanMessage}`,
            ].join('\n')
        );
    }
}

async function getJudgePage(browser) {
    const contexts = browser.contexts();
    const pages = contexts.flatMap((context) => context.pages());
    const existing = pages.find((page) => {
        const url = page.url();
        return url.includes('/assignment/programList.jsp') && url.includes(`assignID=${ASSIGN_ID}`);
    });

    if (existing) {
        await existing.bringToFront().catch(() => {});
        await existing.waitForLoadState('domcontentloaded', { timeout: 30000 }).catch(() => {});
        return existing;
    }

    const context = contexts[0] || await browser.newContext();
    const page = await context.newPage();
    await page.goto(JUDGE_URL, { waitUntil: 'domcontentloaded', timeout: 30000 });
    return page;
}

async function ensureSubmitPage(page) {
    if (!page.url().includes(`assignID=${ASSIGN_ID}`)) {
        await page.goto(JUDGE_URL, { waitUntil: 'domcontentloaded', timeout: 30000 });
    }

    const fileInputCount = await page.locator('#CGFILE').count();
    const submitButtonCount = await page.locator('#cgSubmitBtn').count();
    const frameCount = await page.locator('iframe#showmessageFrame').count();

    if (fileInputCount !== 1 || submitButtonCount !== 1 || frameCount !== 1) {
        throw new Error(
            [
                'The judge submit form was not found.',
                'Check that the debug Chrome window is logged in and opened at:',
                `  ${JUDGE_URL}`,
            ].join('\n')
        );
    }

    const hasSubmitHandler = await page.evaluate(() => typeof window.filesubmit === 'function').catch(() => false);
    if (!hasSubmitHandler) {
        throw new Error('The judge submit handler was not loaded. Reload the page and retry.');
    }
}

function normalizeText(text) {
    return (text || '').replace(/\u00a0/g, ' ').replace(/\r/g, '').trim();
}

async function readResultText(page) {
    const body = page.frameLocator('iframe#showmessageFrame').locator('body');
    await body.waitFor({ state: 'attached', timeout: 10000 });
    return normalizeText(await body.innerText({ timeout: 10000 }));
}

function firstMatch(text, regex) {
    return text.match(regex)?.[1]?.trim() || null;
}

function numberMatch(text, regex) {
    const value = firstMatch(text, regex);
    return value === null ? null : Number(value);
}

function parseJudgeResult(rawText) {
    const text = normalizeText(rawText);
    const memoryValue = firstMatch(text, /平均占用内存\s*[:：]\s*([0-9.]+)\s*([KMGT]?)/i);
    const memoryUnit = text.match(/平均占用内存\s*[:：]\s*[0-9.]+\s*([KMGT]?)/i)?.[1] || null;

    const verdictKeywords = [
        '完全正确',
        '部分正确',
        '答案错误',
        '编译错误',
        '运行错误',
        '运行超时',
        '时间超限',
        '内存超限',
        '格式错误',
        '等待评测',
        '正在评测',
        '系统错误',
    ];

    let verdict = null;
    for (const keyword of verdictKeywords) {
        if (text.includes(keyword)) {
            verdict = keyword;
            break;
        }
    }

    if (!verdict) {
        const dataVerdicts = [...text.matchAll(/测试数据\d+\s+([^\s]+)/g)].map((match) => match[1]);
        verdict = dataVerdicts.length ? dataVerdicts[dataVerdicts.length - 1] : null;
    }

    const compileStatus = text.includes('成功编译,但有警告信息') || text.includes('成功编译，但有警告信息')
        ? '成功编译,但有警告信息'
        : text.includes('成功编译')
            ? '成功编译'
            : text.includes('编译错误')
                ? '编译错误'
                : null;

    const cpuSeconds = numberMatch(text, /平均CPU时间\s*[:：]\s*([0-9.]+)\s*S/i);
    const wallSeconds = numberMatch(text, /平均墙钟时间\s*[:：]\s*([0-9.]+)\s*S/i);
    const lastSubmissionTime = firstMatch(text, /最后一次提交时间\s*[:：]\s*([^\n]+)/);

    const transient = verdict === '等待评测' || verdict === '正在评测' || /正在处理|等待评测|正在评测/.test(text);
    const complete = !transient && Boolean(wallSeconds !== null || cpuSeconds !== null || verdict || compileStatus);

    return {
        lastSubmissionTime,
        verdict,
        compileStatus,
        memory: memoryValue === null ? null : {
            value: Number(memoryValue),
            unit: memoryUnit || null,
            text: `${memoryValue}${memoryUnit || ''}`,
        },
        cpuSeconds,
        wallSeconds,
        complete,
    };
}

function buildRecord(parsed, sourceInfo, page) {
    return {
        recordedAt: new Date().toISOString(),
        sourceFile: sourceInfo ? path.basename(sourceInfo.path) : null,
        sourcePath: sourceInfo ? sourceInfo.path : null,
        sourceBytes: sourceInfo ? sourceInfo.size : null,
        assignID: ASSIGN_ID,
        problemID: PROBLEM_ID,
        language: PROGRAM_LANGUAGE,
        pageUrl: page.url(),
        judgeSubmittedAt: parsed.lastSubmissionTime,
        verdict: parsed.verdict,
        compileStatus: parsed.compileStatus,
        memory: parsed.memory,
        cpuSeconds: parsed.cpuSeconds,
        wallSeconds: parsed.wallSeconds,
    };
}

function formatSeconds(value) {
    return value === null || Number.isNaN(value) ? 'n/a' : `${value.toFixed(5)}s`;
}

function printSummary(record, prefix = 'result') {
    const memory = record.memory?.text || 'n/a';
    const verdict = record.verdict || record.compileStatus || 'n/a';
    const source = record.sourceFile ? ` source=${record.sourceFile}` : '';
    console.log(
        `${prefix}${source} wall=${formatSeconds(record.wallSeconds)} cpu=${formatSeconds(record.cpuSeconds)} memory=${memory} verdict=${verdict}`
    );
}

async function waitForResult(page, beforeText, timeoutMs) {
    const before = normalizeText(beforeText);
    const startedAt = Date.now();
    let lastText = '';
    let lastParsed = null;

    while (Date.now() - startedAt < timeoutMs) {
        await page.waitForTimeout(1000);

        let text = '';
        try {
            text = await readResultText(page);
        } catch {
            continue;
        }

        if (!text) {
            continue;
        }

        lastText = text;
        lastParsed = parseJudgeResult(text);
        const changed = before ? text !== before : true;

        if (changed && lastParsed.complete) {
            return { text, parsed: lastParsed };
        }
    }

    const tail = lastText ? `\nLast result text:\n${lastText.slice(0, 1000)}` : '';
    const parsed = lastParsed ? `\nLast parsed result:\n${JSON.stringify(lastParsed, null, 2)}` : '';
    throw new Error(`Timed out waiting for judge result after ${timeoutMs} ms.${parsed}${tail}`);
}

async function submitSource(page, sourceInfo) {
    await ensureSubmitPage(page);

    const beforeText = await readResultText(page).catch(() => '');
    const fileInput = page.locator('#CGFILE');
    const submitButton = page.locator('#cgSubmitBtn');

    if (!(await submitButton.isEnabled())) {
        await page.reload({ waitUntil: 'domcontentloaded', timeout: 30000 });
        await ensureSubmitPage(page);
    }

    await fileInput.setInputFiles(sourceInfo.path);
    await submitButton.click();

    return await waitForResult(page, beforeText, DEFAULT_TIMEOUT_MS);
}

async function parseCurrent(page) {
    await ensureSubmitPage(page);
    const text = await readResultText(page);
    const parsed = parseJudgeResult(text);
    if (!parsed.complete) {
        throw new Error('The current result frame does not contain a complete judge result yet.');
    }
    return { text, parsed };
}

async function main() {
    const opts = parseArgs(process.argv.slice(2));
    if (opts.help) {
        console.log(usage());
        return;
    }

    const sourceInfo = opts.parseCurrent ? null : await validateSource(opts.source);
    const browser = await connectChrome();
    const page = await getJudgePage(browser);

    if (opts.parseCurrent) {
        const { parsed } = await parseCurrent(page);
        const record = buildRecord(parsed, null, page);
        printSummary(record, 'current');
        return;
    }

    const { parsed } = await submitSource(page, sourceInfo);
    const record = buildRecord(parsed, sourceInfo, page);
    await appendFile(resultLogPath, `${JSON.stringify(record)}\n`, 'utf8');
    printSummary(record, 'submitted');
    console.log(`saved=${resultLogPath}`);
}

main().then(() => {
    process.exit(0);
}).catch((error) => {
    console.error(error.message);
    process.exit(1);
});
