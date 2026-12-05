use v5.40;
use Test2::V0;
use lib 't/lib';
use PerCUDATest;
use PerCUDA ();
use PerCUDA::Engine::GPU;

# Looking for a GPU and configuring a package must leave the caller's $@
# alone (an eval of the caller may be unwinding or about to be inspected).

sub keeps ($name, $code) {
    eval { die "boom\n" };
    $code->();
    is $@, "boom\n", $name;
}

keeps 'context_available' => sub { PerCUDA::Engine::GPU->context_available };

# a device that does not exist makes the lookup fail, which uses eval inside
keeps 'context_available of a missing device' => sub { PerCUDA::Engine::GPU->context_available(9999) };

for my $engine (both_engines()) {
    keeps "configure(engine => $engine)"     => sub { PerCUDA::configure(engine => $engine) };
    keeps "configure({ engine => $engine })" => sub { PerCUDA::configure({ engine => $engine }) };
}
keeps 'configure(a context)' => sub { PerCUDA::configure(PerCUDA->context(engine => 'perl')) };

sub k ($in, $out) { my $i = thread_index(); $out->[$i] = $in->[$i] }
keeps "new (engine => $_)" => sub { PerCUDA->new(source => \&k, engine => $_) }
    for both_engines();

# the error of a bad call is still reported, not the old $@
eval { die "boom\n" };
like dies { PerCUDA::configure(engine => 'nope') },
    qr/engine/, 'configure still reports its errors';

done_testing;
