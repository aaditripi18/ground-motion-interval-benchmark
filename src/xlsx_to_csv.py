import sys,openpyxl,csv
src,dst=sys.argv[1:3]
wb=openpyxl.load_workbook(src,read_only=True,data_only=True)
print([ (w.title,w.max_row,w.max_column) for w in wb.worksheets])
ws=max(wb.worksheets,key=lambda w:(w.max_row or 0)*(w.max_column or 0))
n=0
with open(dst,'w',newline='',encoding='utf-8') as f:
    w=csv.writer(f)
    for r in ws.iter_rows(values_only=True): w.writerow(r);n+=1
print(ws.title,n)
