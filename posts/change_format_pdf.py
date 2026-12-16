import sys
for line in sys.stdin:
    line = line.strip("\n").replace("\u2011", "-")  # Times New Roman lacks the non-breaking hyphen.
    if line.startswith("!["):
        #line = line.split("[](")[1].split(')')[0]
        #print '<img src="%s" title="A dummy picture" alt="The gif" />' % line
        #print '<img href="%s" />' % line
        print(line + '{ height=40% }')
        continue
    if line.lstrip().startswith(("{% embed ", "{% endembed %}")):
        continue
    print(line.replace("$$", "$").replace("XXX", "$$").replace("<br>", "\\\n"))

