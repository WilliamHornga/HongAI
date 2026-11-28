import numpy as np
with open('testdata.csv') as dataset:
    #print(dataset.read())
    rawdata = dataset.read().split('\n')
    input = []
    b = []
    ans = []
    for line in rawdata:
        if line:
            splitline = line.split(',')
            input.append([splitline[0], splitline[1]])
            #b.append(splitline[1])
            ans.append(splitline[2])
    input = np.array(input)
    print(input,ans)
        #print(line)


