internal sealed class NativeThreads : IDisposable
{
    private readonly Barrier barrier = new(1);
    private readonly List<Thread> threads = new();
    private bool stopping;

    public NativeThreads(int count, int length, Action<int, int> computeRange)
    {
        try
        {
            for (int i = 0; i < count; i++)
            {
                int start = (int)((long)i * length / count);
                int end = (int)((long)(i + 1) * length / count);
                var thread = new Thread(() => Work(computeRange, start, end))
                {
                    IsBackground = true
                };

                barrier.AddParticipant();
                try
                {
                    thread.Start();
                }
                catch
                {
                    barrier.RemoveParticipant();
                    throw;
                }

                threads.Add(thread);
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    public void Run()
    {
        barrier.SignalAndWait();
        barrier.SignalAndWait();
    }

    private void Work(Action<int, int> computeRange, int start, int end)
    {
        while (true)
        {
            barrier.SignalAndWait();
            if (stopping)
                return;

            computeRange(start, end);
            barrier.SignalAndWait();
        }
    }

    public void Dispose()
    {
        if (stopping)
            return;

        stopping = true;
        barrier.SignalAndWait();
        foreach (var thread in threads)
            thread.Join();

        barrier.Dispose();
    }
}
