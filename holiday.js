// Holiday frame around every page: lights on three sides, snow in the top bar and a winter scene at the bottom.
// index.html loads this file only when HOLIDAY is true.
(() => {
  const RED = "#b5463c", GREEN = "#4d8055", GOLD = "#d9b13b";
  const svg = (w, h, body) => `url("data:image/svg+xml,${encodeURIComponent(`<svg xmlns='http://www.w3.org/2000/svg' width='${w}' height='${h}'>${body}</svg>`)}")`;
  // One tile of the string has six bulbs on two droops. [position, depth of the wire there, color]
  const BULBS = [[15, 4, RED], [45, 8, GREEN], [75, 4, GOLD], [105, 4, RED], [135, 8, GREEN], [165, 4, GOLD]];
  const bulb = ([x, y, c]) => `<rect x='${x - 2}' y='${y}' width='4' height='4' fill='#777'/><ellipse cx='${x}' cy='${y + 8.5}' rx='3.5' ry='5' fill='${c}'/>`;
  const wire = "<path d='M0 .5Q45 16 90 .5T180 .5' fill='none' stroke='#777'/>".replace("T180 .5", "Q135 16 180 .5");
  const tile = (side, part) => side === "top" ? svg(180, 22, part)
    : svg(22, 180, `<g transform='${side === "left" ? "matrix(0 1 1 0 0 0)" : "matrix(0 1 -1 0 22 0)"}'>${part}</g>`);
  const lights = side => `
    .lights.${side} { background-image: ${tile(side, wire + [0, 2, 4].map(i => bulb(BULBS[i])).join(""))}; }
    .lights.${side}::before { background-image: ${tile(side, [1, 5].map(i => bulb(BULBS[i])).join(""))}; }
    .lights.${side}::after { background-image: ${tile(side, bulb(BULBS[3]))}; }`;
  const flakes = [[20, 14, "*"], [62, 34, "."], [98, 18, "+"], [140, 38, "*"], [178, 12, "."], [215, 30, "*"], [252, 16, "."], [284, 38, "+"]];

  document.head.append(Object.assign(document.createElement("style"), { textContent: `
    :root { --tree: light-dark(${GREEN}, #7fae86); --star: light-dark(#a07c10, ${GOLD}); --berry: light-dark(${RED}, #d9776d); }
    .lights { position: relative; flex: none; }
    .lights::before, .lights::after { content: ""; position: absolute; inset: 0; animation: twinkle 7s ease-in-out infinite; }
    .lights::after { animation-delay: -3.5s; }
    .lights.top { height: 22px; }
    .lights.left, .lights.right { width: 22px; }
    ${["top", "left", "right"].map(lights).join("")}
    @keyframes twinkle { 0%, 60%, 100% { opacity: 1; } 80% { opacity: .25; } }
    @media (prefers-reduced-motion: reduce) { body:not(.local) .lights::before, body:not(.local) .lights::after { animation: none; } }
    #projects { align-self: flex-end; }
    #sub { padding-top: 10px; }
    .sky { flex: 1; align-self: stretch; min-width: 0; min-height: 34px; margin-top: -8px; color: var(--gray);
      background: ${svg(310, 46, flakes.map(([x, y, c]) => `<text x='${x}' y='${y}' font-family='Menlo,monospace' font-size='12' fill='#999'>${c}</text>`).join(""))}; }
    .wish { margin: 0; color: var(--gray); }
    .middle { flex: 1; min-height: 0; display: flex; }
    .middle main { min-width: 0; }
    .scene { flex: none; margin: 0; overflow: hidden; border-top: 1px solid var(--rule); padding: 4px 0 3px; white-space: pre; user-select: none;
      font: 10px/10px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; color: var(--gray); }
    .scene .t { color: var(--tree); } .scene .s { color: var(--star); } .scene .r { color: var(--berry); }
  ` }));

  // The scene is a grid of characters. Each drawing stands on the bottom line.
  const TREE = ["   *   ", "  /o\\  ", " /  o\\ ", "/_o___\\", "   |   "], SMALL = ["  *  ", " /o\\ ", "/__o\\", "  |  "];
  const HOUSE = ["   ____||_ ", "  /       \\", " /_________\\", "  | [] _ |", "  |___| ||"], SNOWMAN = ["  _  ", " (\") ", "( : )"];
  const W = 96, H = 5, grid = Array.from({ length: H }, () => Array(W).fill([" ", ""]));
  const put = (x, art, color) => art.forEach((line, i) => [...line].forEach((c, k) => { if (c !== " ") grid[H - art.length + i][x + k] = [c, color(c)]; }));
  const tree = c => c === "*" ? "s" : c === "o" ? "r" : "t";
  put(3, TREE, tree); put(11, SMALL, tree); put(20, HOUSE, c => "[]".includes(c) ? "s" : ""); put(35, SNOWMAN, () => ""); put(44, SMALL, tree);
  put(51, TREE, tree); put(66, SNOWMAN, () => ""); put(74, TREE, tree); put(82, SMALL, tree); put(88, SMALL, tree);
  for (const [x, y, c] of [[1, 1, "."], [17, 0, "*"], [34, 0, "."], [41, 1, "*"], [49, 0, "."], [60, 1, "*"], [63, 3, "."], [65, 0, "."], [72, 0, "*"], [83, 0, "."], [94, 0, "*"]]) grid[y][x] = [c, ""];
  for (let x = 0; x < W; x++) if (grid[H - 1][x][0] === " ") grid[H - 1][x] = ["_", ""];

  const make = (tag, cls) => { const e = document.createElement(tag); e.className = cls; e.setAttribute("aria-hidden", "true"); return e; };
  const scene = make("pre", "scene");
  grid.forEach((line, y) => {
    for (let n = 0; n < 6; n++) for (const [c, color] of line) color ? scene.append(Object.assign(document.createElement("span"), { className: color, textContent: c })) : scene.append(c);
    if (y < H - 1) scene.append("\n");
  });
  scene.normalize();
  const header = document.querySelector("header"), main = document.querySelector("main"), middle = document.createElement("div"), wish = document.createElement("p");
  wish.className = "wish"; wish.textContent = "happy holidays";
  header.append(make("div", "sky"), wish); header.after(make("div", "lights top"));
  middle.className = "middle"; main.before(middle); middle.append(make("div", "lights left"), main, make("div", "lights right")); middle.after(scene);
})();
