"""Vector artwork primitives. All positions are in final-size typographic points."""
from copy import deepcopy
from math import atan2, cos, sin
from pathlib import Path
import re
import subprocess

from lxml import etree as ET

SVG = 'http://www.w3.org/2000/svg'
XLINK = 'http://www.w3.org/1999/xlink'
HERE = Path(__file__).resolve().parent
DATA = HERE.parent
INK, MUTED, RULE = '#192e39', '#465c66', '#cad5d8'
BLUE, TEAL, ORANGE, GOLD = '#226792', '#117a73', '#b8502b', '#bc872e'
W = 180 * 72 / 25.4


def elem(parent, tag, **attrs):
    node = ET.SubElement(parent, f'{{{SVG}}}{tag}')
    for key, val in attrs.items():
        node.set(key.replace('_', '-'), str(val))
    return node


def text(parent, x, y, label, size=6.3, color=INK, bold=False, anchor='start'):
    node = elem(parent, 'text', x=x, y=y, fill=color, font_size=size,
                font_weight='bold' if bold else 'normal', text_anchor=anchor)
    node.text = str(label)
    return node


def line(parent, x1, y1, x2, y2, color=RULE, width=.55, dash=None):
    node = elem(parent, 'line', x1=x1, y1=y1, x2=x2, y2=y2,
                stroke=color, stroke_width=width, stroke_linecap='round')
    if dash:
        node.set('stroke-dasharray', dash)
    return node


def path(parent, d, fill='none', stroke='none', width=1, dash=None):
    n = elem(parent, 'path', d=d, fill=fill, stroke=stroke, stroke_width=width,
             stroke_linecap='round', stroke_linejoin='round')
    if dash:
        n.set('stroke-dasharray', dash)
    return n


def circle(p, x, y, r, fill, edge='none', width=.6):
    return elem(p, 'circle', cx=x, cy=y, r=r, fill=fill, stroke=edge, stroke_width=width)


def ellipse(p, x, y, rx, ry, fill, edge='none', width=.6):
    return elem(p, 'ellipse', cx=x, cy=y, rx=rx, ry=ry, fill=fill, stroke=edge, stroke_width=width)


def arrow(p, x1, y1, x2, y2, color=MUTED, width=.8, head=3):
    line(p, x1, y1, x2, y2, color, width)
    a = atan2(y2-y1, x2-x1)
    pts = [(x2-head*cos(a+s), y2-head*sin(a+s)) for s in (-.48,.48)]
    path(p, f'M{x2},{y2} L{pts[0][0]},{pts[0][1]} {pts[1][0]},{pts[1][1]} Z', color)


def section(p, letter, label, y, x=8):
    text(p, x, y, letter, 9, INK, True)
    text(p, x+13, y-.2, label, 7, INK, True)


def paragraph(p, x, y, lines, size=6.2, color=MUTED, step=9):
    for i, label in enumerate(lines):
        text(p, x, y+i*step, label, size, color)


def paper(height, title):
    root = ET.Element(f'{{{SVG}}}svg', nsmap={None:SVG,'xlink':XLINK},
                      width='180mm', height=f'{height*25.4/72:.6f}mm',
                      viewBox=f'0 0 {W:.6f} {height}', attrib={'font-family':'Liberation Sans, Arial, sans-serif'})
    elem(root,'title').text = title
    elem(root,'rect',width=W,height=height,fill='white')
    return root


def import_axes(root, figure, number, x, y, width, height, drop_text=False, data_only=False):
    """Place measured v6 geometry, retaining its projection, aspect and SVG references."""
    src = ET.parse(str(DATA/f'fig{figure}.svg'))
    original = src.xpath(f'//*[@id="axes_{number}"]')[0]
    group = deepcopy(original)
    if data_only:
        for child in list(group):
            if child.get('id','').startswith(('matplotlib.axis','patch_','text_')):
                group.remove(child)
    if drop_text:
        for n in group.xpath('.//*[starts-with(@id,"text_")]'):
            n.getparent().remove(n)
    clip_ref = re.search(r'#([^)]+)', original.xpath('.//@clip-path')[0]).group(1)
    rect = src.xpath('//*[@id=$id]/*', id=clip_ref)[0]
    left, top, sw, sh = (float(rect.get(k)) for k in ('x','y','width','height'))
    scale = min(width/sw,height/sh)
    dest = elem(root,'g',transform=f'translate({x+(width-sw*scale)/2} {y+(height-sh*scale)/2}) scale({scale}) translate({-left} {-top})')
    definitions=elem(dest,'defs')
    # Marker definitions may live in an earlier axes rather than in global defs.
    items=[group]
    seen=set(group.xpath('.//@id'))
    while items:
        item=items.pop()
        refs=set(re.findall(r'url\(#([^)]+)\)|(?:xlink:href|href)="#([^"]+)"',ET.tostring(item,encoding='unicode')))
        for first,second in refs:
            ref=first or second
            if ref not in seen:
                dep=deepcopy(src.xpath('//*[@id=$id]',id=ref)[0])
                definitions.append(dep)
                seen.add(ref)
                items.append(dep)
    dest.append(group)
    prefix=f's{figure}a{number}_'
    for n in dest.iter():
        for k,v in list(n.attrib.items()):
            if k=='id':
                n.set(k,prefix+v)
            elif k.endswith('href') and v.startswith('#'):
                n.set(k,'#'+prefix+v[1:])
            elif 'url(#' in v:
                n.set(k,v.replace('url(#','url(#'+prefix))


def export(root, name):
    svg=HERE/f'{name}.svg'
    svg.write_bytes(ET.tostring(root,encoding='UTF-8',xml_declaration=True))
    for kind in ('pdf','png'):
        args=['inkscape',str(svg),'--export-filename='+str(HERE/f'{name}.{kind}')]
        if kind=='png':
            args.append('--export-dpi=300')
        subprocess.run(args,check=True,stdout=subprocess.DEVNULL)
