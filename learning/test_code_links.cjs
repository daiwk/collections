// 标准库 VM 只读模拟 DOM：验证实际产物，不访问尚未部署的对应代码网址。
'use strict';
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const site = path.join(__dirname, 'llm-interview');
const data = JSON.parse(fs.readFileSync(path.join(site, '_source/code-links.json'), 'utf8'));
const code = fs.readFileSync(path.join(site, '_assets/code-links.js'), 'utf8');
const base = 'https://daiwk.github.io/coding-practice/';
let assertions = 0;

function host() {
  return {
    lines: [],
    querySelector(selector) {
      if (selector === '.code-counterpart') return this.lines[0];
      assert.equal(selector, 'h1,h2');
      return {after: line => this.lines.push(line)};
    }
  };
}

function render(source) {
  const article = host();
  const questions = Object.fromEntries(data.questions.map(id => [id, host()]));
  const document = {
    createElement: tag => ({tag, children: [], append(...nodes) { this.children.push(...nodes); }}),
    createTextNode: text => ({text}),
    querySelector: () => article,
    getElementById: id => questions[id]
  };
  const context = {document, location: {pathname: '/collections/learning/llm-interview/' + source}};
  // 加载两次也只能插入一次；避免共享脚本再次装载造成重复导航。
  vm.runInNewContext(code, context, {timeout: 1000});
  vm.runInNewContext(code, context, {timeout: 1000});
  return {article, questions};
}

function checkLink(section, href) {
  assert.equal(section.lines.length, 1);
  const line = section.lines[0];
  assert.equal(line.className, 'code-counterpart');
  assert.equal(line.children[0].tag, 'a');
  assert.equal(line.children[0].href, href);
  assert.ok(line.children[0].textContent);
  assertions++;
}

for (const [source, id] of Object.entries(data.sources)) {
  checkLink(render(source).article, base + 'topics/' + id + '/');
}
for (const source of [
  'foundations/product-decisions/foundation-prompt.html',
  'practice/design-debug/deep-dives/technical-decisions-collaboration.html',
  'index.html', 'unknown.html'
]) {
  assert.equal(render(source).article.lines.length, 0);
  assertions++;
}
const social = render('practice/interview.html');
assert.equal(social.article.lines.length, 0);
for (const id of data.questions) {
  checkLink(social.questions[id], base + 'docs/SOCIAL_INTERVIEW.md.html#' + id);
}

const marker = '// coding-practice counterpart loader (managed by learning/link_code.py)';
for (const source of ['_assets/lesson.js', '_assets/deep-dives/study.js']) {
  const text = fs.readFileSync(path.join(site, source), 'utf8');
  assert.equal(text.split(marker).length, 2);
  // The same loader must be inert when render_dives.js requires study.js in Node.
  vm.runInNewContext(text.slice(text.indexOf(marker)), {}, {timeout: 1000});
  const scripts = [];
  const origin = 'https://daiwk.github.io/collections/learning/llm-interview/';
  const document = {
    currentScript: {src: origin + source},
    createElement: tag => { assert.equal(tag, 'script'); return {}; },
    head: {append: script => scripts.push(script)}
  };
  vm.runInNewContext(text.slice(text.indexOf(marker)), {document, URL}, {timeout: 1000});
  assert.equal(scripts.length, 1);
  const actual = new URL(scripts[0].src);
  assert.equal(actual.origin + actual.pathname, origin + '_assets/code-links.js');
  assert.match(actual.search, /^\?v=[a-f0-9]{16}$/);
  assertions++;
}
console.log(`PASS ${assertions} offline DOM and loader cases; no network or repository writes`);
