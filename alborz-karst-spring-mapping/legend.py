"""Update two legend strings in the supplied FigS7 vector PDF. Keep every observation."""
import fitz
from pathlib import Path
import sys
def update(source,dest):
    with fitz.open(source) as d:
        page=d[0]
        words=page.get_text('words')
        assert len([w for w in words if w[4]=='near_RF'])==1
        for w in words:
            if w[4]=='near_RF' or (w[4]=='distance' and w[0]<120):
                page.add_redact_annot(fitz.Rect(w[:4])+(-.3,-.25,.4,.5),fill=(1,1,1))
        page.apply_redactions(images=0,graphics=0)
        page.insert_text((81.1,166.4),'Distance',fontname='tiro',fontsize=7)
        page.insert_text((460,166.4),'RF',fontname='tiro',fontsize=7)
        d.save(dest,garbage=4,deflate=True)
if __name__=='__main__':
    update(sys.argv[1],sys.argv[2])
